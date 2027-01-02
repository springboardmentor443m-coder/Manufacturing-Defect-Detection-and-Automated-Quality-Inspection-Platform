// ========================================
// VISIONINSPECT AI - SITE JAVASCRIPT
// ========================================

// MOBILE SIDEBAR NAVIGATION

const menuButton =
  document.getElementById("menu-toggle") ||
  document.getElementById("menu-button");

const sidebar = document.getElementById("sidebar");

if (menuButton && sidebar) {
  const initiallyOpen = sidebar.classList.contains("open");

  menuButton.setAttribute("aria-expanded", String(initiallyOpen));
  document.body.classList.toggle("nav-open", initiallyOpen);

  function closeNavigation() {
    sidebar.classList.remove("open");
    document.body.classList.remove("nav-open");
    menuButton.setAttribute("aria-expanded", "false");
  }

  function toggleNavigation() {
    const isOpen = sidebar.classList.toggle("open");
    document.body.classList.toggle("nav-open", isOpen);
    menuButton.setAttribute("aria-expanded", String(isOpen));
  }

  menuButton.addEventListener("click", toggleNavigation);

  document.addEventListener("click", (event) => {
    const clickedOutside =
      !sidebar.contains(event.target) &&
      !menuButton.contains(event.target);

    if (
      document.body.classList.contains("nav-open") &&
      clickedOutside
    ) {
      closeNavigation();
    }
  });

  document.addEventListener("keydown", (event) => {
    if (
      event.key === "Escape" &&
      document.body.classList.contains("nav-open")
    ) {
      closeNavigation();
      menuButton.focus();
    }
  });
}


// ========================================
// API CONNECTION STATUS
// ========================================

const apiStatus = document.getElementById("api-status");

if (apiStatus) {
  fetch("/health", { cache: "no-store" })
    .then((response) => {
      if (!response.ok) {
        throw new Error("API unavailable");
      }

      return response.json();
    })
    .then(() => {
      apiStatus.textContent = "API connected";
    })
    .catch(() => {
      apiStatus.textContent = "API unavailable";
    });
}