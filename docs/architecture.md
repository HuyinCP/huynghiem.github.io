# Web chạy thế nào?

Mình viết bài Projects và Achievements trong `src/`. Lệnh `npm run build` tạo các trang của hai mục này và cập nhật Knowledge Graph. Khi mở web, trình duyệt tải HTML, CSS và JavaScript đã có sẵn. [Mã build](../scripts/build.mjs) · [Trang chủ](../index.html)

```mermaid
flowchart TD
    Source["src/ · bài Markdown, mẫu HTML và dữ liệu đồ thị"]
    Build["scripts/build.mjs"]
    Generated["projects.html, achievements.html, knowledge_graph.html<br/>Bài chi tiết trong blog/ và achievements/<br/>assets/js/knowledge-graph-data.js"]
    Manual["index.html, blogs.html, travel.html<br/>Bài viết tay trong blog/ và travel/"]
    Assets["assets/ · CSS, JavaScript, ảnh và PDF"]
    Pages["GitHub Pages"]
    Browser["Trình duyệt"]

    Source -->|đọc nội dung khi build| Build
    Build -->|tạo trang và dữ liệu đồ thị| Generated
    Generated -->|đưa lên GitHub Pages| Pages
    Manual -->|đưa lên cùng repo| Pages
    Assets -->|đưa lên cùng repo| Pages
    Pages -->|trả các tệp tĩnh| Browser
```

Travel tải nền bản đồ từ OpenFreeMap. Bài Project dùng MathJax để hiện công thức. Cấu hình nhánh xuất bản hiện tại trên GitHub Pages chưa được kiểm tra. [Mã bản đồ](../assets/js/travel-map.js#L48-L55) · [Layout bài Project](../src/project-layout.html#L9-L20)

## Ví dụ — làm sáng nút Attention

Mở **Knowledge Graph**, bấm Tab đến **Attention**. Nút này và ba đường nối đến Neural Networks, Self-Attention và Vision Transformer sáng lên. Khi rời nút, đồ thị trở về bình thường.

```mermaid
flowchart TD
    Page["knowledge_graph.html"] -->|nạp dữ liệu| Data["assets/js/knowledge-graph-data.js"]
    Page -->|nạp mã tương tác| Graph["assets/js/knowledge-graph.js"]
    Data -->|cung cấp nút và cạnh| Graph
    Key["Bấm Tab đến Attention"] -->|gọi highlight| Graph
    Graph -->|đổi class trên nút và cạnh| Style["assets/css/style.css · đổi màu và độ mờ"]
```

Muốn sửa nút hoặc cạnh thì mở [dữ liệu gốc](../src/knowledge-graph.json). Muốn sửa cách làm sáng thì mở [hàm highlight](../assets/js/knowledge-graph.js#L297-L324) hoặc [CSS của đồ thị](../assets/css/style.css#L942-L995).

## Ý tưởng để sau — gom dữ liệu Travel

Hiện ngày và link chuyến đi phải khớp ở danh mục và trong dữ liệu bản đồ. Có thể gom chúng vào một tệp để lần sau chỉ sửa một chỗ. [Danh mục](../travel.html#L24-L60) · [Cách bản đồ đối chiếu link](../assets/js/travel-map.js#L309-L337)

```mermaid
flowchart LR
    Trips["src/travel.json · đề xuất"] -->|build danh mục| List["travel.html"]
    Trips -->|build dữ liệu bản đồ| Data["assets/js/travel-data.js · đề xuất"]
    Data -->|đọc điểm dừng và tuyến đi| Map["assets/js/travel-map.js"]
```
