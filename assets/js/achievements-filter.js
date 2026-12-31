const filterButtons = Array.from(document.querySelectorAll(".achievement-filter"));
const groups = Array.from(document.querySelectorAll(".achievement-group"));

function selectCategory(category) {
  for (const button of filterButtons) {
    const active = button.dataset.category === category;
    button.classList.toggle("is-active", active);
    button.setAttribute("aria-pressed", String(active));
  }

  for (const group of groups) {
    group.hidden = category !== "all" && group.dataset.category !== category;
  }
}

for (const button of filterButtons) {
  button.addEventListener("click", () => {
    selectCategory(button.dataset.category || "all");
  });
}
