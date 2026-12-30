import { escapeHtml, renderTemplate } from "./html.mjs";
import { readMarkdownEntries, renderMarkdown } from "./markdown.mjs";

const dateFormat = new Intl.DateTimeFormat("en-US", { dateStyle: "long", timeZone: "UTC" });

export async function readAchievements(directory) {
  const entries = await readMarkdownEntries(directory, ["title", "date", "summary"]);
  const achievements = entries.map(({ fileName, slug, metadata, body }) => {
    if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) {
      throw new Error(`${fileName} must use lowercase words joined by hyphens.`);
    }

    const date = new Date(`${metadata.date}T00:00:00Z`);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(metadata.date) || Number.isNaN(date.getTime()) ||
        date.toISOString().slice(0, 10) !== metadata.date) {
      throw new Error(`${fileName} must use a valid date in YYYY-MM-DD format.`);
    }

    if (metadata.cover && (!metadata.cover.startsWith("assets/images/") || !metadata.cover_alt)) {
      throw new Error(`${fileName} must place its cover under assets/images/ and include 'cover_alt'.`);
    }

    return { slug, metadata, body, dateLabel: dateFormat.format(date), output: `achievements/${slug}.html` };
  });

  return achievements.sort((first, second) => second.metadata.date.localeCompare(first.metadata.date));
}

function renderDate({ metadata, dateLabel }) {
  return `<time class="listing-date" datetime="${metadata.date}">${dateLabel}</time>`;
}

function renderCard(achievement) {
  const { metadata, output } = achievement;
  const cover = metadata.cover
    ? `\n            <img class="achievement-cover" src="${escapeHtml(metadata.cover)}" alt="${escapeHtml(metadata.cover_alt)}" loading="lazy">`
    : "";

  return `        <article>
          <a class="listing achievement-entry" href="${output}">
            ${renderDate(achievement)}
            <h2>${escapeHtml(metadata.title)}</h2>
            <p class="listing-description">${escapeHtml(metadata.summary)}</p>${cover}
          </a>
        </article>`;
}

export function renderAchievementsIndex(layout, achievements) {
  const description = "Milestones, the experiences behind them, and what I learned along the way.";
  const entries = achievements.length
    ? `      <div class="listings">
${achievements.map(renderCard).join("\n\n")}
      </div>`
    : '      <p class="achievement-empty">No stories posted yet.</p>';

  return renderTemplate(layout, {
    root: "",
    title: "Achievements",
    description,
    content: `    <section class="listing-page" aria-labelledby="achievements-title">
      <header class="page-intro">
        <h1 id="achievements-title">Achievements</h1>
        <p>${description}</p>
      </header>
${entries}
    </section>`
  });
}

export function renderAchievementArticle(layout, achievement) {
  const { metadata, body } = achievement;
  const summary = escapeHtml(metadata.summary);
  const cover = metadata.cover
    ? `      <figure class="article-figure">
        <img src="../${escapeHtml(metadata.cover)}" alt="${escapeHtml(metadata.cover_alt)}">
      </figure>

`
    : "";

  return renderTemplate(layout, {
    root: "../",
    title: escapeHtml(metadata.title),
    description: summary,
    content: `    <article class="article achievement-story">
      <p class="article-back"><a href="../achievements.html">All achievements</a></p>
      <header class="article-header">
        ${renderDate(achievement)}
        <h1>${escapeHtml(metadata.title)}</h1>
        <p class="article-lead">${summary}</p>
      </header>

${cover}${renderMarkdown(body)}
    </article>`
  });
}
