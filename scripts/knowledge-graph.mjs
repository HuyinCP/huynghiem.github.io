import { escapeHtml, renderTemplate } from "./html.mjs";

function renderDirectoryCard(node, url, index) {
  const { title, subtitle } = node.directory;
  const number = String(index + 1).padStart(2, "0");
  return `          <a class="graph-project-card" data-project="${escapeHtml(node.id)}" href="${escapeHtml(url)}">
            <span class="graph-card-number">${number}</span>
            <span><strong>${escapeHtml(title)}</strong><small>${escapeHtml(subtitle)}</small></span>
          </a>`;
}

export function renderKnowledgeGraph(layout, graph, projects) {
  const nodesById = new Set(graph.nodes.map(({ id }) => id));
  if (nodesById.size !== graph.nodes.length) {
    throw new Error("Knowledge Graph contains duplicate node IDs.");
  }

  for (const { source, target } of graph.links) {
    if (!nodesById.has(source) || !nodesById.has(target)) {
      throw new Error(`Knowledge Graph link refers to an unknown node: ${source} → ${target}.`);
    }
  }

  const projectUrls = new Map(projects.map(({ slug, output }) => [slug, output]));
  const projectNodes = graph.nodes.filter(({ type }) => type === "project");
  const cards = projectNodes
    .sort((first, second) => first.directory.order - second.directory.order)
    .map((node, index) => {
      const url = projectUrls.get(node.project);
      if (!url) {
        throw new Error(`Knowledge Graph node '${node.id}' refers to an unknown project: ${node.project}.`);
      }
      return renderDirectoryCard(node, url, index);
    })
    .join("\n");

  const nodes = graph.nodes.map(({ id, type, label, x, y }) => ({ id, type, label, x, y }));
  const browserData = JSON.stringify({ nodes, links: graph.links }, null, 2);

  return {
    page: renderTemplate(layout, { cards }),
    data: `const knowledgeGraphData = ${browserData};\n`
  };
}
