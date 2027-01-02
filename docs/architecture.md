# How the Website Works

Project articles are written as Markdown files in `src/`. Running `npm run build` generates the Projects pages and updates the Knowledge Graph data. When a visitor opens the site, the browser loads static HTML, CSS, and JavaScript files directly. [Build script](../scripts/build.mjs) · [Home page](../index.html)

```mermaid
flowchart TD
    Source["src/ · Markdown articles, HTML templates, and graph data"]
    Build["scripts/build.mjs"]
    Generated["projects.html, knowledge_graph.html<br/>Generated project pages in blog/<br/>assets/js/knowledge-graph-data.js"]
    Manual["index.html, blogs.html, achievements.html, travel.html<br/>Handwritten posts in blog/"]
    Assets["assets/ · CSS, JavaScript, images, and PDF"]
    Pages["GitHub Pages"]
    Browser["Browser"]

    Source -->|reads source files during build| Build
    Build -->|generates pages and graph data| Generated
    Generated -->|deployed to GitHub Pages| Pages
    Manual -->|deployed in the same repo| Pages
    Assets -->|deployed in the same repo| Pages
    Pages -->|serves static files| Browser
```

The Travel page loads map tiles from OpenFreeMap, and project pages use MathJax to render equations. [Map script](../assets/js/travel-map.js#L48-L56) · [Project page layout](../src/project-layout.html#L9-L20)

## Example — Highlighting the Attention Node

Open **Knowledge Graph** and press `Tab` to focus **Attention**. That node and its three edges connecting to **Neural Networks**, **Self-Attention**, and **Vision Transformer** are highlighted, while unrelated nodes dim. Moving focus away resets the graph.

```mermaid
flowchart TD
    Page["knowledge_graph.html"] -->|loads data| Data["assets/js/knowledge-graph-data.js"]
    Page -->|loads interaction script| Graph["assets/js/knowledge-graph.js"]
    Data -->|provides nodes and edges| Graph
    Key["Focus Attention with Tab"] -->|calls highlight| Graph
    Graph -->|toggles CSS classes on nodes and edges| Style["assets/css/style.css · updates colors and opacity"]
```

To edit nodes or links, update the [graph source data](../src/knowledge-graph.json). To change highlight behavior or appearance, edit the [`highlight` function](../assets/js/knowledge-graph.js#L306-L325) or the [graph styles](../assets/css/style.css#L1175-L1241).

## Future Idea — Unifying Travel Data

Currently, the trip list lives in [travel.html](../travel.html#L28-L58) and the map coordinates live in [travel-map.js](../assets/js/travel-map.js#L69-L116). They can be consolidated into a single source file later so trips only need to be updated in one place.

```mermaid
flowchart LR
    Trips["src/travel.json · proposed"] -->|builds list| List["travel.html"]
    Trips -->|builds map data| Data["assets/js/travel-data.js · proposed"]
    Data -->|reads stops and routes| Map["assets/js/travel-map.js"]
```
