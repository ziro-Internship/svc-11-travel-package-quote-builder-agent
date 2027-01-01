/* TravelQuote AI — Customer Web Chat Controller
 *
 * Security notes:
 * - All user messages, assistant responses, citations, catalog cards, itineraries,
 *   and quotation fields are rendered strictly via textContent / safe DOM APIs
 *   (no raw HTML injection).
 * - Schema-aware helpers guarantee objects/arrays are never coerced to "[object Object]".
 * - No API keys, admin tokens, or customer personal data are stored in localStorage.
 * - Only the opaque conversation thread_id is kept in sessionStorage for tab reload
 *   convenience; server-side ownership is enforced via HttpOnly cookie + CSRF token.
 */
(function (root) {
  "use strict";

  const SESSION_KEY = "tq_active_thread_id";
  const MAX_MESSAGE_LEN = 4000;
  const REQUEST_TIMEOUT_MS = 45000;

  // ---------------------------------------------------------------------------
  // Safe value normalization (never emits [object Object], undefined, null, NaN)
  // ---------------------------------------------------------------------------

  function toSafeText(value, fallback) {
    const fb = fallback !== undefined ? fallback : "";
    if (value === null || value === undefined) return fb;
    if (typeof value === "string") {
      const cleaned = value.trim();
      if (cleaned === "undefined" || cleaned === "null" || cleaned === "[object Object]") {
        return fb;
      }
      if (/traceback\s+\(most recent call last\)/i.test(cleaned)) {
        return fb || "An internal error occurred while processing your request. Please try again.";
      }
      return cleaned;
    }
    if (typeof value === "number") {
      return Number.isFinite(value) ? String(value) : fb;
    }
    if (typeof value === "boolean") {
      return value ? "Yes" : "No";
    }
    if (Array.isArray(value)) {
      const parts = [];
      for (const item of value) {
        const txt = toSafeText(item, "");
        if (txt) parts.push(txt);
      }
      return parts.length > 0 ? parts.join("\n") : fb;
    }
    if (typeof value === "object") {
      // LangChain / Gemini structured content block or message payload
      const preferredKeys = [
        "text",
        "message",
        "reply",
        "summary",
        "content",
        "title",
        "name",
        "activity_name",
        "description",
      ];
      for (const key of preferredKeys) {
        if (Object.prototype.hasOwnProperty.call(value, key) && value[key] !== value) {
          const extracted = toSafeText(value[key], "");
          if (extracted) return extracted;
        }
      }
      return fb;
    }
    return fb;
  }

  function formatMoney(value, currency) {
    const cur = toSafeText(currency, "INR");
    if (value === null || value === undefined || value === "") return "—";
    if (typeof value === "number") {
      return Number.isFinite(value) ? cur + " " + value.toLocaleString("en-IN") : "—";
    }
    const text = toSafeText(value, "");
    if (!text) return "—";
    return cur + " " + text;
  }

  function formatActivityItem(act) {
    if (typeof act === "string") return toSafeText(act, "");
    if (act && typeof act === "object") {
      const name = toSafeText(act.name || act.title || act.activity_name || act.description, "");
      const dur = toSafeText(act.duration || act.visit_duration_hours, "");
      if (name && dur) return name + " (" + dur + (String(dur).includes("hr") ? "" : " hrs") + ")";
      if (name) return name;
      return toSafeText(act, "");
    }
    return toSafeText(act, "");
  }

  function formatDateSafe(value) {
    const text = toSafeText(value, "");
    if (!text) return "";
    if (text === "Invalid Date") return "";
    return text;
  }

  function statusBadgeClass(status) {
    const s = toSafeText(status, "").toLowerCase();
    if (s === "approved" || s === "sent") return "badge badge-approved";
    if (s === "rejected" || s === "invalidated") return "badge badge-rejected";
    if (s === "pending approval" || s === "pending" || s === "awaiting_approval") {
      return "badge badge-pending";
    }
    return "badge badge-info";
  }

  function makeEl(doc, tag, className, text) {
    const node = doc.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) {
      node.textContent = toSafeText(text, "");
    }
    return node;
  }

  // ---------------------------------------------------------------------------
  // Schema-aware safe DOM renderers (pure functions taking `doc`)
  // ---------------------------------------------------------------------------

  function renderTextMessage(doc, container, rawText, hasSeparateSources) {
    const text = toSafeText(rawText, "");
    if (!text) {
      container.appendChild(makeEl(doc, "p", null, "No response text was returned."));
      return;
    }

    const lines = text.split(/\r?\n/);
    let currentList = null;

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line) {
        currentList = null;
        continue;
      }
      if (hasSeparateSources && /^source\s*:/i.test(line)) {
        currentList = null;
        continue;
      }
      if (/^[-*]\s+/.test(line)) {
        if (!currentList) {
          currentList = makeEl(doc, "ul", "formatted-list");
          container.appendChild(currentList);
        }
        currentList.appendChild(makeEl(doc, "li", null, line.replace(/^[-*]\s+/, "")));
      } else {
        currentList = null;
        container.appendChild(makeEl(doc, "p", null, line));
      }
    }

    if (container.lastChild && container.lastChild.tagName === "P") {
      container.lastChild.style.marginBottom = "0";
    }
  }

  function renderClarification(doc, extras) {
    const box = makeEl(doc, "div", "clarification-box");
    const known = extras && extras.known_details && typeof extras.known_details === "object"
      ? extras.known_details
      : null;
    if (!known) return null;

    const tags = [];
    if (known.destination) tags.push("Destination: " + toSafeText(known.destination));
    if (known.duration_days) tags.push("Duration: " + toSafeText(known.duration_days) + " day(s)");
    if (known.start_date && known.end_date) {
      tags.push("Dates: " + formatDateSafe(known.start_date) + " to " + formatDateSafe(known.end_date));
    }
    if (known.adults) {
      tags.push(
        "Travellers: " +
          toSafeText(known.adults) +
          " adult(s)" +
          (known.children ? ", " + toSafeText(known.children) + " child(ren)" : "")
      );
    } else if (known.total_travellers) {
      tags.push("Group size: " + toSafeText(known.total_travellers) + " member(s)");
    }
    if (known.budget !== null && known.budget !== undefined && known.budget !== "") {
      tags.push("Budget: " + formatMoney(known.budget, known.currency || "INR"));
    }
    if (known.hotel_category) tags.push("Hotel: " + toSafeText(known.hotel_category));
    if (known.transport_preference) tags.push("Transport: " + toSafeText(known.transport_preference));

    if (tags.length === 0) return null;
    box.appendChild(makeEl(doc, "div", "citations-title", "Saved Trip Details"));
    const chipRow = makeEl(doc, "div", "detail-chips");
    for (const tag of tags) {
      chipRow.appendChild(makeEl(doc, "span", "detail-chip", tag));
    }
    box.appendChild(chipRow);
    return box;
  }

  function renderHotelOptions(doc, hotels, notice) {
    if (!Array.isArray(hotels) || hotels.length === 0) return null;
    const card = makeEl(doc, "div", "catalog-card");
    card.appendChild(makeEl(doc, "div", "section-heading", "Hotel Options (Synthetic Catalog)"));
    const grid = makeEl(doc, "div", "option-grid");

    for (const h of hotels) {
      if (!h || typeof h !== "object") continue;
      const item = makeEl(doc, "div", "option-item");
      const name = toSafeText(h.hotel_name, "Hotel Option");
      const cat = toSafeText(h.hotel_category, "");
      const header = makeEl(doc, "div", "option-header");
      header.appendChild(makeEl(doc, "strong", "option-title", name));
      if (cat) header.appendChild(makeEl(doc, "span", "badge badge-info", cat));
      item.appendChild(header);

      const metaParts = [];
      if (h.room_type) metaParts.push(toSafeText(h.room_type) + " room");
      if (h.max_occupancy) metaParts.push("Up to " + toSafeText(h.max_occupancy) + " guests");
      if (h.meal_plan) metaParts.push(toSafeText(h.meal_plan));
      if (metaParts.length > 0) {
        item.appendChild(makeEl(doc, "div", "option-meta", metaParts.join(" · ")));
      }

      const rateLine = formatMoney(h.rate_per_night, h.currency || "INR") + " / night";
      const roomsNote = h.required_rooms
        ? " (" + toSafeText(h.required_rooms) + (Number(h.required_rooms) === 1 ? " room" : " rooms") + " needed)"
        : "";
      item.appendChild(makeEl(doc, "div", "option-price", rateLine + roomsNote));
      grid.appendChild(item);
    }

    card.appendChild(grid);
    if (notice) {
      card.appendChild(makeEl(doc, "div", "message-meta", toSafeText(notice, "")));
    }
    return card;
  }

  function renderTransportOptions(doc, options, notice) {
    if (!Array.isArray(options) || options.length === 0) return null;
    const card = makeEl(doc, "div", "catalog-card");
    card.appendChild(makeEl(doc, "div", "section-heading", "Transportation Options (Synthetic Catalog)"));
    const grid = makeEl(doc, "div", "option-grid");

    for (const t of options) {
      if (!t || typeof t !== "object") continue;
      const item = makeEl(doc, "div", "option-item");
      const header = makeEl(doc, "div", "option-header");
      header.appendChild(makeEl(doc, "strong", "option-title", toSafeText(t.vehicle_type, "Vehicle")));
      header.appendChild(
        makeEl(doc, "span", "badge badge-info", t.ac_available ? "AC" : "Non-AC")
      );
      item.appendChild(header);

      const metaParts = [];
      if (t.seating_capacity) metaParts.push("Seats " + toSafeText(t.seating_capacity));
      if (t.included_km_per_day) metaParts.push(toSafeText(t.included_km_per_day) + " km/day included");
      if (t.driver_allowance !== null && t.driver_allowance !== undefined) {
        metaParts.push("Driver allowance " + formatMoney(t.driver_allowance, t.currency || "INR") + "/day");
      }
      if (metaParts.length > 0) {
        item.appendChild(makeEl(doc, "div", "option-meta", metaParts.join(" · ")));
      }
      item.appendChild(
        makeEl(doc, "div", "option-price", formatMoney(t.rate_per_day, t.currency || "INR") + " / day")
      );
      grid.appendChild(item);
    }

    card.appendChild(grid);
    if (notice) {
      card.appendChild(makeEl(doc, "div", "message-meta", toSafeText(notice, "")));
    }
    return card;
  }

  function renderItinerary(doc, days, isPreliminary, notice) {
    if (!Array.isArray(days) || days.length === 0) return null;
    const section = makeEl(doc, "div", "itinerary-section");
    const heading = isPreliminary ? "Preliminary Day-wise Itinerary" : "Day-wise Itinerary";
    section.appendChild(makeEl(doc, "div", "section-heading", heading));

    const list = makeEl(doc, "div", "itinerary-list");
    for (const day of days) {
      if (!day || typeof day !== "object") {
        const plain = toSafeText(day, "");
        if (plain) list.appendChild(makeEl(doc, "div", "itinerary-item", plain));
        continue;
      }

      const item = makeEl(doc, "div", "itinerary-item");
      const dayNum = toSafeText(day.day_number, "—");
      const dateText = formatDateSafe(day.travel_date);
      const title = toSafeText(day.title || day.destination, "Planned Day");
      const head = "Day " + dayNum + (dateText ? " (" + dateText + ")" : "") + ": " + title;
      item.appendChild(makeEl(doc, "div", "itinerary-day-title", head));

      if (Array.isArray(day.activities) && day.activities.length > 0) {
        const ul = makeEl(doc, "ul", "itinerary-activities");
        for (const act of day.activities) {
          const formatted = formatActivityItem(act);
          if (formatted) ul.appendChild(makeEl(doc, "li", null, formatted));
        }
        if (ul.childNodes.length > 0) item.appendChild(ul);
      } else if (day.activity_name) {
        item.appendChild(makeEl(doc, "div", "option-meta", toSafeText(day.activity_name, "")));
      }

      const notes = toSafeText(day.notes, "");
      if (notes) {
        item.appendChild(makeEl(doc, "div", "message-meta", notes));
      }
      list.appendChild(item);
    }

    section.appendChild(list);
    if (isPreliminary) {
      section.appendChild(
        makeEl(
          doc,
          "div",
          "message-meta",
          toSafeText(notice, "Preliminary itinerary — not a final priced quotation.")
        )
      );
    }
    return section;
  }

  function renderPricingBreakdown(doc, pricing, currency) {
    if (!pricing || typeof pricing !== "object") return null;
    const cur = toSafeText(pricing.currency || currency, "INR");
    const priceSection = makeEl(doc, "div", "pricing-section");
    priceSection.appendChild(makeEl(doc, "div", "section-heading", "Authoritative Pricing Breakdown"));

    const table = makeEl(doc, "table", "pricing-table");
    const thead = makeEl(doc, "thead");
    const headRow = makeEl(doc, "tr");
    headRow.appendChild(makeEl(doc, "th", null, "Component"));
    headRow.appendChild(makeEl(doc, "th", "amount", "Amount (" + cur + ")"));
    thead.appendChild(headRow);
    table.appendChild(thead);

    const tbody = makeEl(doc, "tbody");
    const markupLabel =
      "Agency Markup" +
      (pricing.markup_value !== undefined && pricing.markup_value !== null && pricing.markup_value !== ""
        ? " (" + toSafeText(pricing.markup_value) + (pricing.markup_type === "percentage" ? "%" : "") + ")"
        : "");
    const rows = [
      ["Hotel Cost", pricing.hotel_cost, ""],
      ["Transportation Cost", pricing.transport_cost, ""],
      ["Sightseeing Cost", pricing.sightseeing_cost, ""],
      ["Additional Charges", pricing.additional_cost, ""],
      ["Subtotal", pricing.subtotal, "subtotal-row"],
      [markupLabel, pricing.markup_amount, ""],
      ["GST (" + toSafeText(pricing.gst_percentage, "5") + "%)", pricing.gst_amount, ""],
      ["Final Package Price", pricing.total_price, "total-row"],
    ];
    for (const [label, amt, cls] of rows) {
      const tr = makeEl(doc, "tr", cls);
      tr.appendChild(makeEl(doc, "td", null, label));
      tr.appendChild(makeEl(doc, "td", "amount", formatMoney(amt, cur)));
      tbody.appendChild(tr);
    }
    table.appendChild(tbody);
    priceSection.appendChild(table);
    return priceSection;
  }

  function renderPolicySources(doc, sources, notice) {
    if (!Array.isArray(sources) || sources.length === 0) return null;
    const box = makeEl(doc, "div", "citations-box");
    box.appendChild(makeEl(doc, "div", "citations-title", "Retrieved Policy Sources"));
    const list = makeEl(doc, "ul", "citation-list");
    for (const src of sources) {
      if (!src || typeof src !== "object") continue;
      const parts = [];
      if (src.source_filename) parts.push(toSafeText(src.source_filename));
      if (src.section) parts.push("Section: " + toSafeText(src.section));
      if (src.chunk_id) parts.push("[" + toSafeText(src.chunk_id) + "]");
      list.appendChild(makeEl(doc, "li", null, parts.join(" — ") || "Synthetic knowledge base"));
    }
    box.appendChild(list);
    if (notice) {
      const note = makeEl(doc, "div", "message-meta", toSafeText(notice, ""));
      note.style.marginTop = "6px";
      box.appendChild(note);
    }
    return box;
  }

  function renderApprovalStatus(doc, q) {
    if (!q || typeof q !== "object") return null;
    const statusText = toSafeText(q.quote_status || q.approval_status, "Pending Approval");
    return makeEl(doc, "span", statusBadgeClass(statusText), statusText);
  }

  function renderQuotation(doc, q) {
    if (!q || typeof q !== "object") return null;
    const card = makeEl(doc, "div", "quote-card");

    const header = makeEl(doc, "div", "quote-card-header");
    const titleWrap = makeEl(doc, "div");
    titleWrap.appendChild(
      makeEl(
        doc,
        "div",
        "quote-title",
        "Quotation " + toSafeText(q.quote_id, "—") + " · v" + toSafeText(q.quote_version, "1")
      )
    );
    const subParts = [];
    if (q.destination) subParts.push(toSafeText(q.destination));
    if (q.duration_days) {
      const nights =
        q.nights !== null && q.nights !== undefined
          ? q.nights
          : Math.max(0, Number(q.duration_days) - 1);
      subParts.push(toSafeText(q.duration_days) + "D/" + toSafeText(nights) + "N");
    }
    titleWrap.appendChild(makeEl(doc, "div", "quote-subtitle", subParts.join(" · ") || "Travel Package"));

    header.appendChild(titleWrap);
    const badge = renderApprovalStatus(doc, q);
    if (badge) header.appendChild(badge);
    card.appendChild(header);

    const body = makeEl(doc, "div", "quote-card-body");

    if (!q.is_approved) {
      body.appendChild(
        makeEl(
          doc,
          "div",
          "draft-warning",
          "DRAFT — Awaiting authorized travel agency staff approval. This quotation has not been approved or delivered."
        )
      );
    }

    const grid = makeEl(doc, "div", "quote-grid");
    const travellers =
      (q.adults ? toSafeText(q.adults) + " Adult(s)" : "—") +
      (q.children ? ", " + toSafeText(q.children) + " Child(ren)" : "");
    const dates =
      q.start_date && q.end_date
        ? formatDateSafe(q.start_date) + " to " + formatDateSafe(q.end_date)
        : "—";
    const hotelText =
      q.hotel && typeof q.hotel === "object"
        ? [q.hotel.hotel_name, q.hotel.hotel_category, q.hotel.room_type]
            .map((v) => toSafeText(v, ""))
            .filter(Boolean)
            .join(" · ")
        : toSafeText(q.hotel_category, "—");
    const transportText =
      q.transport && typeof q.transport === "object"
        ? [q.transport.vehicle_type, q.transport.ac_available ? "AC" : "Non-AC"]
            .map((v) => toSafeText(v, ""))
            .filter(Boolean)
            .join(" · ")
        : toSafeText(q.transport_preference, "—");
    const budgetText =
      q.budget_summary && typeof q.budget_summary === "object" && q.budget_summary.budget_status
        ? toSafeText(q.budget_summary.budget_status, "—")
        : q.budget
          ? "Budget: " + formatMoney(q.budget, q.currency)
          : "—";

    const fields = [
      ["Destination", toSafeText(q.destination, "—")],
      ["Travel Dates", dates],
      ["Travellers", travellers],
      ["Hotel", hotelText || "—"],
      ["Transport", transportText || "—"],
      ["Budget Status", budgetText],
    ];
    for (const [label, value] of fields) {
      const f = makeEl(doc, "div", "quote-field");
      f.appendChild(makeEl(doc, "div", "quote-field-label", label));
      f.appendChild(makeEl(doc, "div", "quote-field-value", value));
      grid.appendChild(f);
    }
    body.appendChild(grid);

    const itinNode = renderItinerary(doc, q.itinerary, false);
    if (itinNode) body.appendChild(itinNode);

    const priceNode = renderPricingBreakdown(doc, q.pricing_breakdown, q.currency);
    if (priceNode) body.appendChild(priceNode);

    card.appendChild(body);

    const footer = makeEl(doc, "div", "quote-card-footer");
    footer.appendChild(
      makeEl(
        doc,
        "span",
        null,
        "Delivery status: " + toSafeText(q.delivery_status, "not_sent") + " · Synthetic demonstration pricing"
      )
    );
    if (q.is_approved && q.pdf_download_url) {
      const link = makeEl(doc, "a", "btn btn-primary", "Download Approved PDF");
      link.href = toSafeText(q.pdf_download_url, "#");
      link.setAttribute("rel", "noopener");
      footer.appendChild(link);
    } else {
      footer.appendChild(makeEl(doc, "span", null, "PDF unlocked after staff approval"));
    }
    card.appendChild(footer);
    return card;
  }

  function renderError(doc, message) {
    return makeEl(doc, "div", "draft-warning", toSafeText(message, "An unexpected error occurred."));
  }

  function renderResponseContent(doc, wrap, role, text, extras) {
    const safeExtras = extras && typeof extras === "object" ? extras : null;
    const hasSources = Boolean(
      safeExtras && Array.isArray(safeExtras.document_sources) && safeExtras.document_sources.length > 0
    );
    const bubble = makeEl(doc, "div", "bubble");
    if (role === "assistant") {
      renderTextMessage(doc, bubble, text, hasSources);
    } else {
      bubble.textContent = text === null || text === undefined ? "" : String(text);
    }
    wrap.appendChild(bubble);

    if (!safeExtras) return;

    if (safeExtras.workflow_status === "clarification_needed" && safeExtras.known_details) {
      const clarNode = renderClarification(doc, safeExtras);
      if (clarNode) wrap.appendChild(clarNode);
    }

    if (Array.isArray(safeExtras.hotel_options) && safeExtras.hotel_options.length > 0) {
      const hotelNode = renderHotelOptions(doc, safeExtras.hotel_options, safeExtras.synthetic_data_notice);
      if (hotelNode) wrap.appendChild(hotelNode);
    }

    if (Array.isArray(safeExtras.transport_options) && safeExtras.transport_options.length > 0) {
      const transportNode = renderTransportOptions(doc, safeExtras.transport_options, safeExtras.synthetic_data_notice);
      if (transportNode) wrap.appendChild(transportNode);
    }

    // Standalone itinerary card when not already inside a quotation card
    if (!safeExtras.quotation && Array.isArray(safeExtras.itinerary) && safeExtras.itinerary.length > 0) {
      const itinNode = renderItinerary(
        doc,
        safeExtras.itinerary,
        Boolean(safeExtras.is_preliminary),
        safeExtras.synthetic_data_notice
      );
      if (itinNode) wrap.appendChild(itinNode);
    }

    if (hasSources) {
      const citeNode = renderPolicySources(
        doc,
        safeExtras.document_sources,
        safeExtras.synthetic_policy_notice
      );
      if (citeNode) wrap.appendChild(citeNode);
    }

    if (safeExtras.quotation) {
      const qNode = renderQuotation(doc, safeExtras.quotation);
      if (qNode) wrap.appendChild(qNode);
    }

    if (safeExtras.response_type === "error" || safeExtras.workflow_status === "error") {
      wrap.appendChild(renderError(doc, safeExtras.detail || text));
    }
  }

  // Export pure helpers for automated Node.js regression testing
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {
      toSafeText,
      formatMoney,
      formatActivityItem,
      renderTextMessage,
      renderClarification,
      renderHotelOptions,
      renderTransportOptions,
      renderItinerary,
      renderPricingBreakdown,
      renderPolicySources,
      renderApprovalStatus,
      renderQuotation,
      renderError,
      renderResponseContent,
    };
  }

  // Skip browser initialization when required from Node.js tests
  if (typeof document === "undefined" || !root) {
    return;
  }

  const state = {
    threadId: null,
    csrfToken: null,
    isSending: false,
  };

  const els = {
    statusDot: document.getElementById("statusDot"),
    statusText: document.getElementById("statusText"),
    sessionIdDisplay: document.getElementById("sessionIdDisplay"),
    errorBanner: document.getElementById("errorBanner"),
    errorText: document.getElementById("errorText"),
    errorDismiss: document.getElementById("errorDismiss"),
    chatMessages: document.getElementById("chatMessages"),
    chatForm: document.getElementById("chatForm"),
    messageInput: document.getElementById("messageInput"),
    sendBtn: document.getElementById("sendBtn"),
    newChatBtn: document.getElementById("newChatBtn"),
    suggestions: document.getElementById("suggestions"),
    charCount: document.getElementById("charCount"),
  };

  if (!els.chatForm || !els.chatMessages) return;

  function showError(message) {
    els.errorText.textContent = toSafeText(message, "An error occurred.");
    els.errorBanner.hidden = false;
  }

  function hideError() {
    els.errorBanner.hidden = true;
    els.errorText.textContent = "";
  }

  function getCookie(name) {
    const parts = document.cookie ? document.cookie.split(";") : [];
    for (const part of parts) {
      const idx = part.indexOf("=");
      if (idx === -1) continue;
      const k = part.slice(0, idx).trim();
      if (k === name) return decodeURIComponent(part.slice(idx + 1).trim());
    }
    return null;
  }

  function setBusy(busy) {
    state.isSending = busy;
    els.sendBtn.disabled = busy;
    els.newChatBtn.disabled = busy;
    els.messageInput.disabled = busy;
    const chips = els.suggestions.querySelectorAll(".suggestion-chip");
    chips.forEach((chip) => {
      chip.disabled = busy;
    });
    els.sendBtn.textContent = busy ? "Sending…" : "Send";
  }

  function scrollToBottom() {
    els.chatMessages.scrollTop = els.chatMessages.scrollHeight;
  }

  function renderWelcomeMessage() {
    els.chatMessages.replaceChildren();
    appendMessage(
      "assistant",
      "Welcome to TravelQuote AI! I can help you plan customized travel packages, calculate accurate INR quotations using our deterministic pricing engine, and answer travel policy questions from our synthetic knowledge base.\n\nTry asking: \"Plan a 5-day Munnar trip for four adults.\" or click a suggested question below."
    );
  }

  function appendMessage(role, text, extras) {
    const row = makeEl(document, "div", "message-row " + (role === "user" ? "user" : "assistant"));
    const avatar = makeEl(document, "div", "avatar", role === "user" ? "You" : "TQ");
    avatar.setAttribute("aria-hidden", "true");

    const wrap = makeEl(document, "div", "bubble-wrap");
    renderResponseContent(document, wrap, role, text, extras);

    const time = new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
    wrap.appendChild(
      makeEl(document, "div", "message-meta", (role === "user" ? "Customer" : "TravelQuote AI") + " · " + time)
    );

    row.appendChild(avatar);
    row.appendChild(wrap);
    els.chatMessages.appendChild(row);
    scrollToBottom();
    return row;
  }

  function appendLoadingBubble() {
    const row = makeEl(document, "div", "message-row assistant");
    row.id = "loadingBubble";
    const avatar = makeEl(document, "div", "avatar", "TQ");
    avatar.setAttribute("aria-hidden", "true");

    const wrap = makeEl(document, "div", "bubble-wrap");
    const bubble = makeEl(document, "div", "bubble");
    const indicator = makeEl(document, "div", "typing-indicator");
    indicator.setAttribute("aria-label", "Assistant is thinking");
    indicator.appendChild(makeEl(document, "span", "typing-dot"));
    indicator.appendChild(makeEl(document, "span", "typing-dot"));
    indicator.appendChild(makeEl(document, "span", "typing-dot"));
    bubble.appendChild(indicator);
    wrap.appendChild(bubble);

    row.appendChild(avatar);
    row.appendChild(wrap);
    els.chatMessages.appendChild(row);
    scrollToBottom();
  }

  function removeLoadingBubble() {
    const node = document.getElementById("loadingBubble");
    if (node) node.remove();
  }

  async function checkHealth() {
    try {
      const res = await fetch("/health", { method: "GET", credentials: "same-origin" });
      if (!res.ok) throw new Error("Health check failed");
      els.statusDot.classList.remove("offline");
      els.statusText.textContent = "Connected";
    } catch (_err) {
      els.statusDot.classList.add("offline");
      els.statusText.textContent = "Offline";
    }
  }

  async function createNewSession() {
    hideError();
    try {
      const res = await fetch("/api/sessions", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Accept": "application/json" },
      });
      if (!res.ok) {
        throw new Error("Could not create a new conversation session.");
      }
      const data = await res.json();
      state.threadId = data.thread_id;
      state.csrfToken = data.csrf_token || getCookie("tq_csrf");
      try {
        sessionStorage.setItem(SESSION_KEY, state.threadId);
      } catch (_e) {
        // Ignore storage errors in restricted browsing modes
      }
      els.sessionIdDisplay.textContent = state.threadId;
      renderWelcomeMessage();
    } catch (err) {
      showError(err.message || "Unable to initialize session.");
    }
  }

  async function initSession() {
    let saved = null;
    try {
      saved = sessionStorage.getItem(SESSION_KEY);
    } catch (_e) {
      saved = null;
    }
    const csrf = getCookie("tq_csrf");
    if (saved && csrf) {
      try {
        const res = await fetch("/api/sessions/" + encodeURIComponent(saved), {
          method: "GET",
          credentials: "same-origin",
        });
        if (res.ok) {
          state.threadId = saved;
          state.csrfToken = csrf;
          els.sessionIdDisplay.textContent = saved;
          renderWelcomeMessage();
          return;
        }
      } catch (_e) {
        // Fall through to create a fresh session
      }
    }
    await createNewSession();
  }

  function extractErrorDetail(payload, fallback) {
    if (!payload) return fallback;
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) return payload.detail.map((x) => toSafeText(x, "")).filter(Boolean).join("; ");
    return fallback;
  }

  async function sendMessage(rawText) {
    if (state.isSending) return;
    hideError();

    const message = String(rawText || "").trim();
    if (!message) {
      showError("Please enter a message before sending.");
      return;
    }
    if (message.length > MAX_MESSAGE_LEN) {
      showError("Message exceeds the maximum length of " + MAX_MESSAGE_LEN + " characters.");
      return;
    }
    if (!state.threadId) {
      await createNewSession();
      if (!state.threadId) return;
    }

    appendMessage("user", message);
    els.messageInput.value = "";
    els.charCount.textContent = "0 / " + MAX_MESSAGE_LEN;
    setBusy(true);
    appendLoadingBubble();

    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);

    try {
      const headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
      };
      const csrf = state.csrfToken || getCookie("tq_csrf");
      if (csrf) headers["X-CSRF-Token"] = csrf;

      const res = await fetch("/chat", {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify({
          thread_id: state.threadId,
          message,
        }),
        signal: controller.signal,
      });

      removeLoadingBubble();

      let payload = null;
      try {
        payload = await res.json();
      } catch (_e) {
        payload = null;
      }

      if (!res.ok) {
        const msg = extractErrorDetail(
          payload,
          res.status === 403
            ? "Your session expired or does not own this conversation. Click New Conversation to start again."
            : "The server returned an error (HTTP " + res.status + "). Please try again."
        );
        showError(msg);
        return;
      }

      hideError();
      const replyText = toSafeText(
        payload && (payload.reply !== undefined ? payload.reply : payload.message),
        "No response received from the assistant."
      );
      appendMessage("assistant", replyText, payload);
    } catch (err) {
      removeLoadingBubble();
      if (err && err.name === "AbortError") {
        showError("The request timed out. Please try again.");
      } else {
        showError("Network error while contacting TravelQuote AI. Please check that the server is running.");
      }
    } finally {
      window.clearTimeout(timer);
      setBusy(false);
      els.messageInput.focus();
    }
  }

  // Event bindings
  els.chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(els.messageInput.value);
  });

  els.messageInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage(els.messageInput.value);
    }
  });

  els.messageInput.addEventListener("input", () => {
    els.charCount.textContent = els.messageInput.value.length + " / " + MAX_MESSAGE_LEN;
  });

  els.newChatBtn.addEventListener("click", () => {
    if (state.isSending) return;
    createNewSession();
  });

  els.errorDismiss.addEventListener("click", hideError);

  els.suggestions.addEventListener("click", (event) => {
    const btn = event.target.closest(".suggestion-chip");
    if (!btn || state.isSending) return;
    const prompt = btn.getAttribute("data-prompt");
    if (prompt) sendMessage(prompt);
  });

  // Boot
  checkHealth();
  initSession();
})(typeof window !== "undefined" ? window : null);
