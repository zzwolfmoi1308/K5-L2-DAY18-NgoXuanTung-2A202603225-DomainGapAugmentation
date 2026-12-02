# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603225
Link fork GitHub: https://github.com/zzwolfmoi1308/K5-L2-DAY18-NgoXuanTung-2A202603225-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (NVIDIA L4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả sau khi rà lại nhãn và chạy lệnh `python scripts/lab.py labels`:

- Tập `test_real` (24 ảnh): tổng `99 car`, `22 person` (so với nhãn gán sẵn: giữ nguyên `109`, chỉnh `11`, thêm `1`, xóa `23`).
- Tập `real_train` (30 ảnh): tổng `136 car`, `15 person` (so với nhãn gán sẵn: giữ nguyên `140`, chỉnh `3`, thêm `8`, xóa `34`).

Các lỗi phổ biến của nhãn gán sẵn từ YOLO26x là gán thừa người đang đi xe đạp thành `person`, gán nhầm phần taplo/nắp capo của chính xe gắn camera thành `car` (ví dụ ở góc dưới bên trái ảnh `r019.jpg`), vẽ box chưa sát hoặc bỏ sót một số vật thể nhỏ và bị che khuất một phần.

Trường hợp khó quyết định nhất khi rà nhãn là người đi bộ bị che mặt bằng ô xám bảo vệ quyền riêng tư trong ảnh `r024.jpg` và người đang ngồi trên xe đạp dừng sát vỉa hè trong ảnh `r029.jpg`. Với `r024.jpg`, do ô xám chỉ là lớp che danh tính chứ không phải vật cản thật, tôi vẽ box `person` bao gồm cả phần đầu đến chân và ôm sát bề ngang thân người. Với `r029.jpg`, tôi bỏ không gán nhãn vì người đó đang ngồi trên xe đạp, đúng theo quy tắc loại bỏ người đi xe đạp/xe máy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): …

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | … | … | … | … |
| synth_only | … | … | … | … |

…

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

…

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

…
