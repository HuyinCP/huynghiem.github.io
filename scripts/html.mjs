export const escapeHtml = (value = "") =>
  String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");

export function renderTemplate(template, values) {
  return template.replace(/\{\{\s*([a-z_]+)\s*\}\}/g, (_, key) => values[key] ?? "");
}

export function renderDifficultyTag(rawDifficulty, wrapperClass) {
  const level = Number.parseInt(String(rawDifficulty || ""), 10);
  if (!Number.isInteger(level) || level < 1 || level > 5) {
    return "";
  }

  const filled = "★".repeat(level);
  const empty = "☆".repeat(5 - level);
  const emptyMarkup = empty
    ? `<span class="difficulty-stars-empty">${empty}</span>`
    : "";

  return `        <div class="${wrapperClass}">
          <span class="difficulty-tag" aria-label="Difficulty: ${level} out of 5 stars">
            <span class="difficulty-label">Difficulty</span>
            <span class="difficulty-stars" aria-hidden="true">${filled}${emptyMarkup}</span>
          </span>
        </div>`;
}

