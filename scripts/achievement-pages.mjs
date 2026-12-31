import { escapeHtml, renderTemplate } from "./html.mjs";
import { readMarkdownEntries, renderMarkdown } from "./markdown.mjs";

const fullDateFormat = new Intl.DateTimeFormat("en-US", { dateStyle: "long", timeZone: "UTC" });
const monthDateFormat = new Intl.DateTimeFormat("en-US", { year: "numeric", month: "long", timeZone: "UTC" });
const CATEGORY_ORDER = ["Competitive Programming", "AI Competitions", "Scholarships"];

function slugifyCategory(label) {
  return label
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
}

function parseAchievementDate(fileName, value, labelOverride) {
  let sortKey;
  let defaultLabel;

  if (/^\d{4}-\d{2}-\d{2}$/.test(value)) {
    const date = new Date(`${value}T00:00:00Z`);
    if (Number.isNaN(date.getTime()) || date.toISOString().slice(0, 10) !== value) {
      throw new Error(`${fileName} must use a valid date in YYYY, YYYY-MM, or YYYY-MM-DD format.`);
    }
    sortKey = value;
    defaultLabel = fullDateFormat.format(date);
  } else if (/^\d{4}-\d{2}$/.test(value)) {
    const date = new Date(`${value}-01T00:00:00Z`);
    if (Number.isNaN(date.getTime()) || date.toISOString().slice(0, 7) !== value) {
      throw new Error(`${fileName} must use a valid date in YYYY, YYYY-MM, or YYYY-MM-DD format.`);
    }
    sortKey = `${value}-00`;
    defaultLabel = monthDateFormat.format(date);
  } else if (/^\d{4}$/.test(value)) {
    sortKey = `${value}-00-00`;
    defaultLabel = value;
  } else {
    throw new Error(`${fileName} must use a valid date in YYYY, YYYY-MM, or YYYY-MM-DD format.`);
  }

  return { sortKey, dateLabel: labelOverride || defaultLabel };
}

function compareAchievements(first, second) {
  return (
    first.order - second.order ||
    second.sortKey.localeCompare(first.sortKey) ||
    first.slug.localeCompare(second.slug, "en")
  );
}

export async function readAchievements(directory) {
  const entries = await readMarkdownEntries(directory, ["title", "date"]);
  const achievements = entries.map(({ fileName, slug, metadata, body }) => {
    if (!/^[a-z0-9]+(?:-[a-z0-9]+)*$/.test(slug)) {
      throw new Error(`${fileName} must use lowercase words joined by hyphens.`);
    }

    const { sortKey, dateLabel } = parseAchievementDate(fileName, metadata.date, metadata.date_label);

    const order = metadata.order ? Number(metadata.order) : Infinity;
    if (metadata.order && (!Number.isSafeInteger(order) || order < 1)) {
      throw new Error(`${fileName} must use a positive integer for 'order'.`);
    }

    if (metadata.cover && (!metadata.cover.startsWith("assets/images/") || !metadata.cover_alt)) {
      throw new Error(`${fileName} must place its cover under assets/images/ and include 'cover_alt'.`);
    }

    const category = metadata.category || "Other";

    return {
      slug,
      metadata,
      body,
      category,
      categorySlug: slugifyCategory(category),
      order,
      sortKey,
      dateLabel,
      output: `achievements/${slug}.html`
    };
  });

  return achievements.sort(compareAchievements);
}

function renderDate({ metadata, dateLabel }) {
  return `<time class="listing-date" datetime="${escapeHtml(metadata.date)}">${escapeHtml(dateLabel)}</time>`;
}

function renderCard(achievement) {
  const { metadata, output } = achievement;
  const summary = metadata.summary
    ? `\n              <p class="listing-description">${escapeHtml(metadata.summary)}</p>`
    : "";
  const cover = metadata.cover
    ? `\n              <img class="achievement-cover" src="${escapeHtml(metadata.cover)}" alt="${escapeHtml(metadata.cover_alt)}" loading="lazy">`
    : "";

  return `          <article>
            <a class="listing achievement-entry" href="${output}">
              ${renderDate(achievement)}
              <h3>${escapeHtml(metadata.title)}</h3>${summary}${cover}
            </a>
          </article>`;
}

function groupAchievements(achievements) {
  const buckets = new Map();
  for (const achievement of achievements) {
    if (!buckets.has(achievement.category)) {
      buckets.set(achievement.category, []);
    }
    buckets.get(achievement.category).push(achievement);
  }

  const orderedCategories = [
    ...CATEGORY_ORDER.filter((category) => buckets.has(category)),
    ...[...buckets.keys()].filter((category) => !CATEGORY_ORDER.includes(category)).sort((a, b) => a.localeCompare(b, "en"))
  ];

  return orderedCategories.map((category) => ({
    category,
    slug: slugifyCategory(category),
    items: buckets.get(category).sort(compareAchievements)
  }));
}

export function renderAchievementsIndex(layout, achievements) {
  const description = "Milestones, the experiences behind them, and what I learned along the way.";
  let bodyContent = '      <p class="achievement-empty">No stories posted yet.</p>';
  let scripts = "";

  if (achievements.length) {
    const groups = groupAchievements(achievements);
    const filterButtons = [
      `        <button type="button" class="achievement-filter is-active" data-category="all" aria-pressed="true">All <span class="achievement-filter-count">${achievements.length}</span></button>`,
      ...groups.map(
        ({ category, slug, items }) =>
          `        <button type="button" class="achievement-filter" data-category="${escapeHtml(slug)}" aria-pressed="false">${escapeHtml(category)} <span class="achievement-filter-count">${items.length}</span></button>`
      )
    ].join("\n");

    const groupSections = groups.map(({ category, slug, items }) => {
      const headingId = `category-${escapeHtml(slug)}`;
      return `        <section class="achievement-group" data-category="${escapeHtml(slug)}" aria-labelledby="${headingId}">
          <div class="achievement-group-header">
            <h2 id="${headingId}">${escapeHtml(category)}</h2>
          </div>
          <div class="listings">
${items.map(renderCard).join("\n\n")}
          </div>
        </section>`;
    }).join("\n\n");

    bodyContent = `      <div class="achievement-filters" role="group" aria-label="Filter achievements by category">
${filterButtons}
      </div>

      <div class="achievement-groups">
${groupSections}
      </div>`;
    scripts = '\n  <script defer src="assets/js/achievements-filter.js"></script>';
  }

  return renderTemplate(layout, {
    root: "",
    title: "Achievements",
    description,
    scripts,
    content: `    <section class="listing-page" aria-labelledby="achievements-title">
      <header class="page-intro">
        <h1 id="achievements-title">Achievements</h1>
        <p>${description}</p>
      </header>
${bodyContent}
    </section>`
  });
}

export function renderAchievementArticle(layout, achievement) {
  const { metadata, body, category } = achievement;
  const description = escapeHtml(metadata.summary || metadata.title);
  const categoryLine = metadata.category
    ? `\n        <p class="graph-eyebrow">${escapeHtml(category)}</p>`
    : "";
  const lead = metadata.summary
    ? `\n        <p class="article-lead">${escapeHtml(metadata.summary)}</p>`
    : "";
  const cover = metadata.cover
    ? `      <figure class="article-figure">
        <img src="../${escapeHtml(metadata.cover)}" alt="${escapeHtml(metadata.cover_alt)}">
      </figure>

`
    : "";

  return renderTemplate(layout, {
    root: "../",
    title: escapeHtml(metadata.title),
    description,
    scripts: "",
    content: `    <article class="article achievement-story">
      <p class="article-back"><a href="../achievements.html">All achievements</a></p>
      <header class="article-header">${categoryLine}
        ${renderDate(achievement)}
        <h1>${escapeHtml(metadata.title)}</h1>${lead}
      </header>

${cover}${renderMarkdown(body)}
    </article>`
  });
}
