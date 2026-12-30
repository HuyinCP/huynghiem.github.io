# Thêm bài Project

1. Sao chép [mẫu Project](projects/_template.md) thành `src/projects/ten-bai.md`. Viết nội dung, điền `summary` cho thẻ Projects và dùng `order` nếu muốn đổi vị trí.
2. Nếu muốn đưa bài vào Knowledge Graph, thêm một nút với trường `project` là `ten-bai` rồi nối các chủ đề liên quan trong `links`. [Dữ liệu Knowledge Graph](knowledge-graph.json)
3. Chạy `npm run build`, mở Projects và kiểm tra thẻ dẫn đến đúng bài trong `blog/`. Lưu Markdown cùng các tệp đã sinh.

Xem thêm [web chạy thế nào](../docs/architecture.md) và [muốn sửa thì mở tệp nào](../docs/file-organization.md).
