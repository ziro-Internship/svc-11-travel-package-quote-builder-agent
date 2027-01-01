/* TravelQuote AI — Protected Admin Approval Panel Controller
 *
 * Security notes:
 * - No admin tokens or secrets are hardcoded or stored in localStorage.
 * - Authentication uses server-side HttpOnly cookie + in-memory CSRF token.
 * - All quotation fields are rendered via textContent / safe DOM builders.
 */
(function () {
  "use strict";

  const state = {
    authenticated: false,
    reviewerName: null,
    csrfToken: null,
    isBusy: false,
  };

  const els = {
    adminError: document.getElementById("adminError"),
    adminErrorText: document.getElementById("adminErrorText"),
    adminErrorDismiss: document.getElementById("adminErrorDismiss"),
    adminSuccess: document.getElementById("adminSuccess"),
    loginSection: document.getElementById("loginSection"),
    workspaceSection: document.getElementById("workspaceSection"),
    adminLoginForm: document.getElementById("adminLoginForm"),
    reviewerNameInput: document.getElementById("reviewerNameInput"),
    adminTokenInput: document.getElementById("adminTokenInput"),
    loginSubmitBtn: document.getElementById("loginSubmitBtn"),
    logoutBtn: document.getElementById("logoutBtn"),
    refreshBtn: document.getElementById("refreshBtn"),
    reviewerSummary: document.getElementById("reviewerSummary"),
    quotationList: document.getElementById("quotationList"),
  };

  function el(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  const REQUEST_TIMEOUT_MS = 30000;

  async function fetchWithTimeout(url, options) {
    const controller = new AbortController();
    const timer = window.setTimeout(() => controller.abort(), REQUEST_TIMEOUT_MS);
    try {
      return await fetch(url, Object.assign({}, options, { signal: controller.signal }));
    } finally {
      window.clearTimeout(timer);
    }
  }

  function showError(msg) {
    els.adminErrorText.textContent = msg;
    els.adminError.hidden = false;
  }

  function hideError() {
    els.adminError.hidden = true;
    els.adminErrorText.textContent = "";
  }

  function showSuccess(msg) {
    els.adminSuccess.textContent = msg;
    els.adminSuccess.hidden = false;
  }

  function hideSuccess() {
    els.adminSuccess.hidden = true;
    els.adminSuccess.textContent = "";
  }

  function formatMoney(value, currency) {
    if (value === null || value === undefined || value === "") return "—";
    return (currency || "INR") + " " + String(value);
  }

  function badgeClass(status) {
    const s = String(status || "").toLowerCase();
    if (s === "approved" || s === "sent") return "badge badge-approved";
    if (s === "rejected" || s === "invalidated" || s === "superseded") return "badge badge-rejected";
    if (s === "pending approval" || s === "pending") return "badge badge-pending";
    return "badge badge-info";
  }

  function extractError(payload, fallback) {
    if (!payload) return fallback;
    if (typeof payload.detail === "string") return payload.detail;
    if (Array.isArray(payload.detail)) return payload.detail.join("; ");
    return fallback;
  }

  function setSignedInUI(signedIn) {
    state.authenticated = signedIn;
    els.loginSection.hidden = signedIn;
    els.workspaceSection.hidden = !signedIn;
    els.logoutBtn.hidden = !signedIn;
    if (signedIn) {
      els.reviewerSummary.textContent = "Signed in as " + (state.reviewerName || "Authorized Staff");
    } else {
      els.reviewerSummary.textContent = "";
      els.quotationList.replaceChildren();
    }
  }

  async function submitDecision(quote, decision, feedback) {
    if (state.isBusy) return;
    hideError();
    hideSuccess();
    state.isBusy = true;

    try {
      const headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
      };
      if (state.csrfToken) headers["X-CSRF-Token"] = state.csrfToken;

      const res = await fetchWithTimeout("/approve", {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify({
          thread_id: quote.thread_id,
          decision,
          approved_by: state.reviewerName || "authorized_agency_staff",
          feedback: feedback || "",
        }),
      });

      let payload = null;
      try {
        payload = await res.json();
      } catch (_e) {
        payload = null;
      }

      if (res.status === 401 || res.status === 503) {
        setSignedInUI(false);
        showError(extractError(payload, "Admin session expired. Please sign in again."));
        return;
      }

      if (!res.ok) {
        showError(extractError(payload, "Failed to submit approval decision (HTTP " + res.status + ")."));
        return;
      }

      showSuccess(
        "Decision '" +
          decision +
          "' recorded for " +
          quote.quote_id +
          " (v" +
          quote.quote_version +
          "). " +
          (payload && payload.reply ? payload.reply : "")
      );
      await loadQuotations();
    } catch (_err) {
      showError("Network error while submitting approval decision.");
    } finally {
      state.isBusy = false;
    }
  }

  async function authorizePayment(quote) {
    if (state.isBusy) return;
    hideError();
    hideSuccess();
    state.isBusy = true;

    try {
      const headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
      };
      if (state.csrfToken) headers["X-CSRF-Token"] = state.csrfToken;

      const res = await fetchWithTimeout("/api/admin/payments/authorize", {
        method: "POST",
        credentials: "same-origin",
        headers,
        body: JSON.stringify({
          quote_id: quote.quote_id,
          quote_version: quote.quote_version,
          authorized_by: state.reviewerName || "authorized_agency_staff",
        }),
      });

      let payload = null;
      try {
        payload = await res.json();
      } catch (_e) {
        payload = null;
      }

      if (!res.ok) {
        showError(extractError(payload, "Failed to authorize sandbox payment."));
        return;
      }

      showSuccess(payload.message || "Sandbox payment authorization granted.");
      await loadQuotations();
    } catch (_err) {
      showError("Network error while authorizing sandbox payment.");
    } finally {
      state.isBusy = false;
    }
  }

  function renderQuotationAdminCard(q) {
    const card = el("div", "admin-card");

    const header = el("div", "admin-toolbar");
    const titleBox = el("div");
    titleBox.appendChild(
      el("h3", null, (q.quote_id || "—") + " · v" + (q.quote_version || 1) + (q.destination ? " (" + q.destination + ")" : ""))
    );
    titleBox.firstChild.style.margin = "0";
    titleBox.firstChild.style.color = "var(--teal-900)";
    titleBox.appendChild(
      el(
        "div",
        "quote-subtitle",
        "Recipient: " +
          (q.recipient_id || "SYNTHETIC_RECIPIENT_001") +
          " · Pending Action: " +
          (q.pending_action_type || "none") +
          " · Thread: " +
          (q.thread_id || "—")
      )
    );

    const badge = el("span", badgeClass(q.quote_status), q.quote_status || "Draft");
    header.appendChild(titleBox);
    header.appendChild(badge);
    card.appendChild(header);

    const p = q.pricing_breakdown || {};
    const cur = p.currency || q.currency || "INR";
    const grid = el("div", "quote-grid");
    const fields = [
      ["Authoritative Total", formatMoney(p.total_price, cur)],
      ["Dates", q.start_date && q.end_date ? q.start_date + " to " + q.end_date : "—"],
      ["Travellers", (q.adults || "—") + " Adult(s)" + (q.children ? ", " + q.children + " Child(ren)" : "")],
      ["Hotel", q.hotel ? q.hotel.hotel_name + " (" + q.hotel.hotel_category + ")" : q.hotel_category || "—"],
      ["Transport", q.transport ? q.transport.vehicle_type : q.transport_preference || "—"],
      ["Approval Status", q.approval_status || "pending"],
      ["Delivery Status", q.delivery_status || "not_sent"],
      ["Payment Auth", q.payment_approved ? "Authorized (Sandbox)" : "Not Authorized"],
    ];
    for (const [label, value] of fields) {
      const f = el("div", "quote-field");
      f.appendChild(el("div", "quote-field-label", label));
      f.appendChild(el("div", "quote-field-value", value));
      grid.appendChild(f);
    }
    card.appendChild(grid);

    const actions = el("div", "admin-quote-actions");

    if (q.admin_pdf_url) {
      const pdfLink = el("a", "btn btn-secondary", "Review Draft/PDF");
      pdfLink.href = q.admin_pdf_url;
      pdfLink.setAttribute("target", "_blank");
      pdfLink.setAttribute("rel", "noopener");
      actions.appendChild(pdfLink);
    }

    const isPending = String(q.approval_status || "").toLowerCase() === "pending";
    if (isPending) {
      const feedbackInput = document.createElement("input");
      feedbackInput.type = "text";
      feedbackInput.className = "feedback-input";
      feedbackInput.maxLength = 500;
      feedbackInput.placeholder = "Optional reviewer note or revision feedback…";
      actions.appendChild(feedbackInput);

      const approveBtn = el("button", "btn btn-success", "Approve & Send");
      approveBtn.type = "button";
      approveBtn.addEventListener("click", () => submitDecision(q, "approve", feedbackInput.value));

      const reviseBtn = el("button", "btn btn-warn", "Request Revision");
      reviseBtn.type = "button";
      reviseBtn.addEventListener("click", () => submitDecision(q, "revise", feedbackInput.value));

      const rejectBtn = el("button", "btn btn-danger", "Reject");
      rejectBtn.type = "button";
      rejectBtn.addEventListener("click", () => submitDecision(q, "reject", feedbackInput.value));

      actions.appendChild(approveBtn);
      actions.appendChild(reviseBtn);
      actions.appendChild(rejectBtn);
    } else if (q.is_approved && !q.payment_approved) {
      const payBtn = el("button", "btn btn-primary", "Authorize Sandbox Payment");
      payBtn.type = "button";
      payBtn.addEventListener("click", () => authorizePayment(q));
      actions.appendChild(payBtn);
    }

    card.appendChild(actions);
    return card;
  }

  async function loadQuotations() {
    hideError();
    try {
      const res = await fetchWithTimeout("/api/admin/quotations", {
        method: "GET",
        credentials: "same-origin",
        headers: { "Accept": "application/json" },
      });
      let payload = null;
      try {
        payload = await res.json();
      } catch (_e) {
        payload = null;
      }

      if (res.status === 401 || res.status === 503) {
        setSignedInUI(false);
        showError(extractError(payload, "Please sign in with valid staff credentials."));
        return;
      }

      if (!res.ok) {
        showError(extractError(payload, "Could not load quotations."));
        return;
      }

      els.quotationList.replaceChildren();
      const items = Array.isArray(payload.quotations) ? payload.quotations : [];
      if (items.length === 0) {
        els.quotationList.appendChild(
          el(
            "div",
            "empty-state",
            "No quotations are currently in the review queue. Start a customer conversation on the web chat page to generate a draft quotation."
          )
        );
        return;
      }

      for (const q of items) {
        els.quotationList.appendChild(renderQuotationAdminCard(q));
      }
    } catch (_err) {
      showError("Network error while loading the approval queue.");
    }
  }

  els.adminLoginForm.addEventListener("submit", async (event) => {
    event.preventDefault();
    hideError();
    hideSuccess();

    const token = els.adminTokenInput.value.trim();
    const reviewerName = els.reviewerNameInput.value.trim() || "Travel Agency Reviewer";
    if (!token) {
      showError("Please enter the server-configured ADMIN_API_TOKEN.");
      return;
    }

    els.loginSubmitBtn.disabled = true;
    try {
      const res = await fetchWithTimeout("/api/admin/login", {
        method: "POST",
        credentials: "same-origin",
        headers: { "Content-Type": "application/json", "Accept": "application/json" },
        body: JSON.stringify({ token, reviewer_name: reviewerName }),
      });

      let payload = null;
      try {
        payload = await res.json();
      } catch (_e) {
        payload = null;
      }

      if (!res.ok) {
        showError(extractError(payload, "Authentication failed (HTTP " + res.status + ")."));
        return;
      }

      els.adminTokenInput.value = "";
      state.reviewerName = payload.reviewer_name || reviewerName;
      state.csrfToken = payload.csrf_token || null;
      setSignedInUI(true);
      await loadQuotations();
    } catch (_err) {
      showError("Network error while signing in.");
    } finally {
      els.loginSubmitBtn.disabled = false;
    }
  });

  els.logoutBtn.addEventListener("click", async () => {
    try {
      await fetch("/api/admin/logout", {
        method: "POST",
        credentials: "same-origin",
      });
    } catch (_e) {
      // Ignore network error on logout
    }
    state.reviewerName = null;
    state.csrfToken = null;
    hideSuccess();
    hideError();
    setSignedInUI(false);
  });

  els.refreshBtn.addEventListener("click", () => {
    hideSuccess();
    loadQuotations();
  });

  els.adminErrorDismiss.addEventListener("click", hideError);
})();
