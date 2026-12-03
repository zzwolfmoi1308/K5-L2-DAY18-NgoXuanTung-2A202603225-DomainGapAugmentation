# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603225
Link fork GitHub: https://github.com/zzwolfmoi1308/K5-L2-DAY18-NgoXuanTung-2A202603225-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Google Colab (NVIDIA T4 GPU)

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

Kết quả sau khi rà lại nhãn và chạy lệnh `python scripts/lab.py labels`:

- Tập `test_real` (24 ảnh): tổng `99 car`, `22 person` (so với nhãn gán sẵn: giữ nguyên `109`, chỉnh `11`, thêm `1`, xóa `23`).
- Tập `real_train` (30 ảnh): tổng `136 car`, `15 person` (so với nhãn gán sẵn: giữ nguyên `140`, chỉnh `3`, thêm `8`, xóa `34`).

Các lỗi phổ biến của nhãn gán sẵn từ YOLO26x là gán thừa người đang đi xe đạp thành `person`, gán nhầm phần taplo/nắp capo của chính xe gắn camera thành `car` (ví dụ ở góc dưới bên trái ảnh `r019.jpg`), vẽ box chưa sát hoặc bỏ sót một số vật thể nhỏ và bị che khuất một phần.

Trường hợp khó quyết định nhất khi rà nhãn là người đi bộ bị che mặt bằng ô xám bảo vệ quyền riêng tư trong ảnh `r024.jpg` và người đang ngồi trên xe đạp dừng sát vỉa hè trong ảnh `r029.jpg`. Với `r024.jpg`, do ô xám chỉ là lớp che danh tính chứ không phải vật cản thật, tôi vẽ box `person` bao gồm cả phần đầu đến chân và ôm sát bề ngang thân người. Với `r029.jpg`, tôi bỏ không gán nhãn vì người đó đang ngồi trên xe đạp, đúng theo quy tắc loại bỏ người đi xe đạp/xe máy.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 63.4

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 46.5 | 65.9 | 27.0 | 94.1 |
| synth_only | 32.1 | 41.4 | 22.9 | 95.5 |

Mô hình `synth_only` đạt tới `95.5` AP50 trên tập mô phỏng `test_synth` nhưng tụt mạnh xuống `32.1` AP50 trên ảnh thật `test_real` (chênh lệch domain gap là `63.4` điểm, Recall chỉ đạt `27.3%`). Khi kiểm tra `results/synth_only_misses.jpg`, ở ảnh `r028.jpg` mô hình bỏ sót gần như toàn bộ xe đỗ trong vùng tối, người đi bộ ở xa và cả chiếc xe bán tải trắng lớn bị cắt một phần ở mép phải; tương tự ở `r015.jpg`, nhiều xe đỗ chồng lấp dưới bóng cây và người đi bộ trên vỉa hè trái đều bị bỏ sót. Nguyên nhân đến từ sự khác biệt rõ rệt giữa hai domain: ảnh thật có độ tương phản nắng–bóng râm gắt, phản chiếu kính lái, nhiều xe đỗ san sát hoặc bị cắt ở mép khung hình, trong khi ảnh mô phỏng CARLA có ánh sáng phẳng, đường phố thoáng và kết cấu bề mặt đơn giản hơn nhiều.

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Tôi chạy lần lượt 6 thử nghiệm (`thu1` đến `thu6`) với `seed = 0`, thay đổi từng yếu tố và theo dõi ảnh `*_batch.jpg`, `*_augmented.jpg` và `*_misses.jpg`:

- **`thu1` (`real: 1`, `synth.count: 200`, không lọc, không augmentation):** Giả thuyết là thêm 200 ảnh mô phỏng sẽ giúp bổ sung dữ liệu so với `real_only`. Kết quả AP50 thật tăng từ `46.5` lên `52.2` (`+5.7`), Precision đạt `81.0`. Tuy nhiên ảnh mô phỏng chứa cả đêm, mưa, sương mù (khác điều kiện ảnh thật) và tỉ lệ ảnh thật bị áp đảo (30 so với 200). Quyết định cho lượt sau: lọc chỉ giữ ảnh ban ngày trời quang và tăng tỉ lệ ảnh thật.
- **`thu2` (`real: 3`, `synth.count: 100`, lọc `night: 0, rain: 0, fog: 0`):** Giả thuyết là lọc 100/112 ảnh mô phỏng ban ngày trời quang để sát domain ảnh thật và lặp 30 ảnh thật 3 lần (90 lượt) sẽ cân bằng hai nguồn dữ liệu hơn. Kết quả AP50 thật tăng tiếp lên `53.9` (đặc biệt AP50 `person` tăng mạnh từ `33.3` lên `39.3`). Quyết định: giữ bộ dữ liệu trộn này làm nền để thử augmentation đơn giản.
- **`thu3` (từ `thu2`, bật augmentation đơn giản `fliplr: 0.5`, `hsv_h: 0.015`, `hsv_s: 0.4`, `hsv_v: 0.3`, `translate: 0.1`, `scale: 0.4`):** Giả thuyết là biến đổi màu sắc và hình học cơ bản sẽ giúp mô hình tổng quát hơn. Kết quả AP50 `car` tăng từ `68.6` lên `72.2` và Precision tăng từ `70.6` lên `77.1`, nhưng AP50 `person` giảm nhẹ xuống `33.4` khiến AP50 chung còn `52.8`. Quyết định: thử thêm augmentation nâng cao `mosaic` để tăng số lượng và mật độ vật thể nhỏ trong mỗi batch.
- **`thu4` (từ `thu3`, thêm augmentation nâng cao `mosaic: 0.8`):** Giả thuyết là ghép 4 ảnh bằng mosaic giúp mô hình học tốt hơn các vật thể bị cắt mép và người đi bộ kích thước nhỏ. Kết quả AP50 thật nhảy vọt lên `58.2` (`car: 72.1`, `person: 44.4`, `Precision: 80.0`), vượt `real_only` tới `+11.7` điểm. Soát ảnh `results/thu4_batch.jpg` thấy các mảnh ghép rõ nét, vật thể còn dễ nhận diện và box bám sát sau khi ghép/thu phóng; trên `results/thu4_misses.jpg`, nhiều xe và người ở `r015.jpg`, `r020.jpg`, `r024.jpg` trước đây bị sót nay đã được phát hiện. Quyết định: giữ `thu4` và thử thêm augmentation offline cho ảnh mô phỏng.
- **`thu5` (từ `thu4`, thêm `offline` với `copies: 1`, `apply_to: "synth"`, `style: "hist"`, `paste_person: 2`, `blur: 1.0`, `jpeg: 30`):** Giả thuyết là khớp màu histogram theo ảnh thật, thêm mờ/nén JPEG và dán thêm người sẽ thu hẹp domain gap hơn nữa. Tuy nhiên kết quả giảm xuống `53.0`. Khi soát `results/thu5_augmented.jpg`, có thể thấy `style: "hist"` làm cháy sáng, đẩy tương phản bầu trời và mặt đường bị ám màu gắt bất tự nhiên, còn các `person` dán thêm nhiều lúc nằm đè lên thân xe buýt CARLA khó phân biệt; đồng thời việc tạo thêm 100 bản sao synth đẩy tỉ lệ synth lên 200/290 làm loãng ảnh thật. Quyết định: bỏ phần `offline` này, quay lại `thu4` để thử tăng độ phân giải và mở khóa backbone.
- **`thu6` (từ `thu4`, tăng `iterations: 800`, `imgsz: 640`, `freeze: 0`):** Giả thuyết là tăng kích thước ảnh lên 640 và mở khóa toàn bộ backbone sẽ phát hiện vật nhỏ tốt hơn. Kết quả Recall đạt cao nhất (`65.3%`) và AP50 `car` đạt `72.9`, nhưng Precision giảm từ `80.0` xuống `69.9` và AP50 `person` giảm xuống `39.0` (AP50 chung `56.0`), cho thấy mở khóa toàn bộ backbone trên tập ảnh thật nhỏ dễ làm mô hình hơi overfit và sinh thêm dự đoán thừa. Do đó tôi chọn `thu4` làm cấu hình cuối cùng.

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 46.5 | 65.9 | 27.0 | 57.0 | 69.0 | 94.1 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 32.1 | 41.4 | 22.9 | 27.3 | 78.6 | 95.5 |
| thu4 | 90+100+0 | 400 | 480 | 10 | 58.2 | 72.1 | 44.4 | 59.5 | 80.0 | 100.0 |
| thu6 | 90+100+0 | 800 | 640 | 0 | 56.0 | 72.9 | 39.0 | 65.3 | 69.9 | 96.8 |
| thu2 | 90+100+0 | 400 | 480 | 10 | 53.9 | 68.6 | 39.3 | 59.5 | 70.6 | 99.6 |
| thu5 | 90+100+100 | 400 | 480 | 10 | 53.0 | 71.3 | 34.7 | 60.3 | 68.9 | 99.8 |
| thu3 | 90+100+0 | 400 | 480 | 10 | 52.8 | 72.2 | 33.4 | 61.2 | 77.1 | 100.0 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 52.2 | 71.1 | 33.3 | 56.2 | 81.0 | 99.6 |

Cấu hình được chọn là **`thu4`** (`real: 3`, `synth: 100` ảnh ban ngày trời quang, augmentation đơn giản kết hợp `mosaic: 0.8`, `iterations: 400`, `imgsz: 480`, `freeze: 10`). Cấu hình này đạt **`58.2` AP50** trên 24 ảnh thật, tăng **`+11.7` điểm AP50** so với baseline `real_only` (`46.5`), trong đó `car` tăng `+6.2` điểm (`65.9` → `72.1`) và `person` tăng `+17.4` điểm (`27.0` → `44.4`), đồng thời giữ Precision cao nhất trong các cấu hình hiệu quả (`80.0`).

Tuy nhiên, kết luận này có một giới hạn quan trọng: toàn bộ 6 thử nghiệm đều được so sánh và chọn lọc trên cùng một tập `test_real` rất nhỏ (chỉ 24 ảnh với 99 `car` và 22 `person`, cùng một `seed = 0`). Vì số lượng mẫu ít (đặc biệt lớp `person` chỉ có 22 box), việc dự đoán đúng hoặc lệch thêm 1–2 vật thể có thể làm AP50 dao động vài điểm, và việc chọn cấu hình tốt nhất lặp đi lặp lại trên cùng 24 ảnh tiềm ẩn nguy cơ thiên lệch lựa chọn (overfit vào tập đánh giá), chưa chắc phản ánh chính xác mức cải thiện trên tập ảnh thật hoàn toàn mới.
