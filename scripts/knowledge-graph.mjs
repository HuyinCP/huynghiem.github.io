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
  for (const node of graph.nodes) {
    if (node.type === "project" && !projectUrls.has(node.project)) {
      throw new Error(`Knowledge Graph node '${node.id}' refers to an unknown project: ${node.project}.`);
    }
  }

  const nodes = graph.nodes.map(({ id, type, label, x, y }) => ({ id, type, label, x, y }));
  const browserData = JSON.stringify({ nodes, links: graph.links }, null, 2);

  return {
    page: layout,
    data: `const knowledgeGraphData = ${browserData};\n`
  };
}
