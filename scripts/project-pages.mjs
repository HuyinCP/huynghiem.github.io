import { readFile, readdir } from "node:fs/promises";
import path from "node:path";
import { escapeHtml, renderDifficultyTag, renderTemplate } from "./html.mjs";
import { renderProjectMarkdown } from "./project-markdown.mjs";

function parseProject(source, fileName) {
  const match = source.match(/^---\r?\n([\s\S]*?)\r?\n---\r?\n/);
  if (!match) {
    throw new Error(`${fileName} is missing front matter.`);
  }

  const metadata = Object.create(null);
  for (const line of match[1].split(/\r?\n/)) {
    const separator = line.indexOf(":");
    if (separator !== -1) {
      metadata[line.slice(0, separator).trim()] = line.slice(separator + 1).trim();
    }
  }

  for (const field of ["title", "description", "lead", "date"]) {
    if (!metadata[field]) {
      throw new Error(`${fileName} is missing '${field}'.`);
    }
  }

  if (metadata.thumbnail && !metadata.thumbnail_alt) {
    throw new Error(`${fileName} is missing 'thumbnail_alt'.`);
  }

  const slug = path.basename(fileName, ".md");
  const output = metadata.output || `blog/${slug}.html`;
  if (!/^blog\/[a-z0-9]+(?:-[a-z0-9]+)*\.html$/.test(output)) {
    throw new Error(`${fileName} has an invalid output path: ${output}`);
  }

  const order = metadata.order ? Number(metadata.order) : Infinity;
  if (metadata.order && (!Number.isSafeInteger(order) || order < 1)) {
    throw new Error(`${fileName} must use a positive integer for 'order'.`);
  }

  return { slug, output, order, metadata, body: source.slice(match[0].length) };
}

export async function readProjects(projectsDirectory) {
  const fileNames = (await readdir(projectsDirectory))
    .filter((fileName) => fileName.endsWith(".md") && !fileName.startsWith("_"))
    .sort();

  if (!fileNames.length) {
    throw new Error("No project source files were found.");
  }

  const projects = await Promise.all(fileNames.map(async (fileName) => {
    const source = await readFile(path.join(projectsDirectory, fileName), "utf8");
    return parseProject(source, fileName);
  }));

  const outputs = new Set();
  for (const project of projects) {
    if (outputs.has(project.output)) {
      throw new Error(`More than one project writes to ${project.output}.`);
    }
    outputs.add(project.output);
  }

  return projects;
}

export function renderProjectArticle(layout, { metadata, body }) {
  const difficulty = renderDifficultyTag(metadata.difficulty, "article-tags");
  return renderTemplate(layout, {
    title: escapeHtml(metadata.title),
    description: escapeHtml(metadata.description),
    lead: escapeHtml(metadata.lead),
    date: escapeHtml(metadata.date),
    difficulty_tag: difficulty ? `\n${difficulty}` : "",
    back_url: escapeHtml(metadata.back_url || "../projects.html"),
    back_label: escapeHtml(metadata.back_label || "Projects"),
    content: renderProjectMarkdown(body)
  });
}

function renderProjectCard({ output, metadata }) {
  const url = escapeHtml(output);
  const title = escapeHtml(metadata.title);
  const summary = escapeHtml(metadata.summary || metadata.lead);
  const difficulty = renderDifficultyTag(metadata.difficulty, "listing-tags");
  const thumbnail = metadata.thumbnail && `          <a href="${url}">
            <img
              class="project-image"
              src="${escapeHtml(metadata.thumbnail)}"
              alt="${escapeHtml(metadata.thumbnail_alt)}"
            >
          </a>`;

  return [
    `        <article class="listing">
          <h2><a href="${url}">${title}</a></h2>
          <p class="listing-description">${summary}</p>`,
    difficulty,
    thumbnail,
    "        </article>"
  ].filter(Boolean).join("\n\n");
}

export function renderProjectsIndex(layout, projects) {
  const cards = [...projects]
    .sort((first, second) => first.order - second.order || first.slug.localeCompare(second.slug, "en"))
    .map(renderProjectCard)
    .join("\n\n");
  return renderTemplate(layout, { cards });
}
