# Editing the website

| To edit | Source |
| --- | --- |
| A project article or its listing | [The project's Markdown file](projects/) |
| The project article layout and equation settings | [project-layout.html](project-layout.html) |
| The Projects index layout | [projects-index.html](projects-index.html) |
| Knowledge Graph topics, projects, and links | [knowledge-graph.json](knowledge-graph.json) |
| The Knowledge Graph page layout | [knowledge-graph-layout.html](knowledge-graph-layout.html) |
| Home, Technical Blog index, or Travel index | [index.html](../index.html), [blogs.html](../blogs.html), or [travel.html](../travel.html) |
| A technical blog post or travel note | Its HTML file in [blog/](../blog/) or [travel/](../travel/) |
| Shared website styling | [assets/css/style.css](../assets/css/style.css) |

## Add a project

1. Copy [the project template](projects/_template.md) to `src/projects/<project-name>.md`, using lowercase words joined by hyphens.
2. Fill in the front matter and write the article. The Projects index uses `summary` when provided and falls back to `lead`. The optional `order` field places the card earlier when its number is lower. Projects without a number appear after the ordered cards.
3. To include the project in the Knowledge Graph, add a project node to [knowledge-graph.json](knowledge-graph.json). Set its `project` to the Markdown filename without `.md`. Add its connections under `links`, using the node IDs.
4. On a new checkout, run `npm ci` to install build dependencies. Run `npm run build` whenever you edit project sources, templates, or graph data.

The build updates `projects.html`, `knowledge_graph.html`, `assets/js/knowledge-graph-data.js`, and the project pages in `blog/`. Each project page uses the Markdown filename by default, such as `blog/project-name.html`. Keep the filenames of published projects stable so existing links continue to work. Commit the generated files along with their sources so GitHub Pages can serve the updates straight from the repository.

Generated files start with a build notice. The standalone posts in `blog/` without that notice are edited directly.
