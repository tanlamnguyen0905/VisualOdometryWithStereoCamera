# Quy ước Git/GitHub cho dự án 

Tham khảo: [Conventional Commits v1.0.0](https://www.conventionalcommits.org/en/v1.0.0/), [GitHub Flow](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/proposing-changes-to-your-work-with-pull-requests/about-branches).

## 1. Đặt tên nhánh

Nhánh chính là `main`. Mọi thay đổi làm trên nhánh riêng (feature branch) rồi gộp về `main` qua Pull Request.

Cú pháp: `<loại>/<mô-tả-ngắn>-kebab-case`

| Loại | Dùng khi | Ví dụ |
|---|---|---|
| `feat/` | thêm tính năng mới | `feat/face-enrollment` |
| `fix/` | sửa lỗi | `fix/login-token-expiry` |
| `test/` | thêm/sửa test | `test/pgvector-suite` |
| `docs/` | chỉ sửa tài liệu | `docs/api-readme` |
| `refactor/` | tái cấu trúc, không đổi hành vi | `refactor/db-session` |
| `chore/` | việc phụ (deps, CI, config) | `chore/update-deps` |

Quy tắc:
- Chữ thường, các từ cách nhau bằng dấu `-`, không dấu tiếng Việt, không khoảng trắng.
- Tên ngắn gọn nhưng mô tả được mục đích; có thể thêm số issue nếu có: `fix/123-login-error`.
- Một nhánh = một việc. Không dồn nhiều tính năng vào một nhánh.
- Nhánh đã merge thì xóa đi.

## 2. Đặt tên commit

Theo [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

```
<type>(<scope>): <mô tả ngắn>

[thân commit — tùy chọn]

[footer — tùy chọn]
```

Các type chuẩn:

| Type | Ý nghĩa |
|---|---|
| `feat` | tính năng mới |
| `fix` | sửa bug |
| `docs` | tài liệu |
| `test` | thêm/sửa test |
| `refactor` | refactor code |
| `chore` | cấu hình, build, deps |
| `perf` | tối ưu hiệu năng |
| `ci` | sửa pipeline CI |

Ví dụ trong dự án này:
```
feat(database): config db and create table users
test(db): add phase 2 database and pgvector tests
fix(api): validate embedding dimension before insert
```

Quy tắc:
- Dòng tiêu đề **≤ 50 ký tự**, viết thường sau dấu hai chấm, không kết thúc bằng dấu chấm.
- Thì hiện tại, mô tả commit *làm gì* ("add", không phải "added").
- Scope là module bị ảnh hưởng: `(database)`, `(api)`, `(auth)`...
- Breaking change: thêm `!` trước dấu hai chấm hoặc footer `BREAKING CHANGE:` — ví dụ `feat(api)!: change response format`.
- Một commit = một thay đổi logic hoàn chỉnh. Không commit code chưa chạy được lên nhánh chung.
- Commit message rõ ràng để dùng cho changelog và `git log` sau này.

## 3. Quy trình làm việc (GitHub Flow)

1. `git switch main && git pull` — cập nhật nhánh chính.
2. Tạo nhánh mới từ `main`.
3. Code + commit theo quy ước trên.
4. `git push -u origin <tên-nhánh>`.
5. Tạo Pull Request về `main`: tiêu đề theo dạng commit (`feat(api): ...`), mô tả rõ đổi gì, cách test.
6. Review: cần ít nhất 1 người approve, CI (nếu có) phải xanh.
7. Merge bằng **squash** (gộp các commit nhỏ thành 1 commit sạch) hoặc merge thường với PR nhỏ.
8. Xóa nhánh sau khi merge.

PR nhỏ (< ~400 dòng diff) được review nhanh và ít conflict hơn — tách PR lớn thành nhiều PR nhỏ.

## 4. Xử lý conflict

Theo [GitHub Docs — Resolving a merge conflict](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/addressing-merge-conflicts/resolving-a-merge-conflict-using-the-command-line):

**Phòng bệnh hơn chữa bệnh:**
- Merge/pull `main` vào nhánh của bạn thường xuyên (1–2 ngày/lần).
- Giữ PR nhỏ, tránh nhiều người sửa cùng một file.

**Khi gặp conflict (dòng lệnh):**

```powershell
git switch feat/my-feature
git pull origin main        # hoặc: git merge main
# Git báo danh sách file conflict
git status                  # xem file "both modified"
```

Mở từng file, tìm marker:

```
<<<<<<< HEAD
(code của nhánh bạn)
=======
(code của main)
>>>>>>> main
```

- Chọn giữ của bạn, của họ, hoặc hợp cả hai — rồi **xóa cả 3 dòng marker**.
- File bị xóa/xóa: giữ lại thì `git add <file>`, muốn xóa thì `git rm <file>`.

```powershell
git add .
git commit                  # commit ghi rõ nội dung resolve
git push
```

Trên GitHub: nếu conflict đơn giản (trùng dòng), có thể bấm nút **Resolve conflicts** ngay trong PR.

**Tuyệt đối không:**
- `git push --force` lên nhánh chung/`main`.
- Resolve conflict mà không hiểu bên kia sửa gì — hỏi người viết đoạn code đó nếu không chắc.

## 5. Những điều cấm

- Không commit trực tiếp lên `main` (trừ hotfix nhỏ đã bàn).
- Không commit file `.env`, mật khẩu, key — secrets đi vào `.env.example` (không giá trị thật).
- Không force-push lên nhánh đang có người khác làm việc.
- Không merge PR của chính mình khi chưa có review (với dự án nhiều người).
