# Adding a New Project

1. Copy the [project template](projects/_template.md) to `src/projects/your-project-slug.md`. Write the article content, fill in `summary` for the Projects listing card, and adjust `order` if you want to change its position.
2. To include the project in the Knowledge Graph, add a node with `"project": "your-project-slug"` and connect its related topics in `links`. [Knowledge Graph data](knowledge-graph.json)
3. Run `npm run build`, open `projects.html`, and verify that the new card links to the generated HTML page inside `blog/`. Commit both the Markdown source and the generated files.

See also [How the website works](../docs/architecture.md) and the [File organization and editing guide](../docs/file-organization.md).
