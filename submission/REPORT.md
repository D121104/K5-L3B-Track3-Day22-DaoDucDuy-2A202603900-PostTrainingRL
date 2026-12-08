# Báo cáo Day 22

**Mục:** Nội dung (kèm tệp, step hoặc ID làm nguồn)

## 1 · Môi trường

[Fork](https://github.com/D121104/K5-L3B-Track3-Day22-DaoDucDuy-2A202603900-PostTrainingRL). Code train `0d9604e`; khóa protocol `6b232e3`; đánh giá held-out `833cde3`.

Run nộp dùng Colab Tesla T4, FP16, Python 3.13.16, TRL 1.19.0, seed 22 (`results/own/manifest.json`). GRPO hoàn tất 60 bước trong 1.060 giây; DAPO trong 1.465 giây.

## 2 · Dữ liệu và calibration

Seed 22. Hai tập train có 240 bài mỗi tập; DAPO có 60 bài mỗi họ trong 4 họ train. Dev có 160 bài; held-out có 200 bài từ hai họ `two_channels` và `two_sites` không dùng để train (`results/data/manifest.json`).

Với G = 8, trung bình xác suất nhóm toàn đúng hoặc toàn sai trên 240 ID mỗi tập là 42,27% cho GRPO và 2,77% cho DAPO (`results/calibration.json`, `predicted_zero_std`). Đây là dự đoán từ accuracy của model gốc, chưa phải tỷ lệ reward zero-std đo lúc train.

## 3 · Trace và metric train

`results/trace.json` đối chiếu reward và advantage từ rollout. Bảng train bên dưới trích từ `results/own/{grpo,dapo}_log.jsonl`. So với dự đoán zero-std 42,27% (GRPO) và 2,77% (DAPO), trung bình 5 bước đầu là 35% và 2,5%; 5 bước cuối là 100% và 96,67% (`results/own/manifest.json`, `first5` và `last5`). Dự đoán dùng correctness của base; log dùng reward lúc train, gồm cả các vòng sinh bù của DAPO.

Từ bước 1 đến 59, correctness tăng từ 56,25% và 65,625% lên 100% ở cả hai; format reward giữ 0,1, phạt độ dài DAPO giữ 0 ở hai mốc. Bước 6 dùng lại rollout bước 5: sau khi policy đã cập nhật, tỷ lệ xác suất có thể lệch 1 và bị clip. Đây không phải tỷ lệ completion bị cắt do chạm giới hạn token.

## 4 · Đánh giá và quyết định

Các bảng dưới lấy từ `results/dev.json` và `results/metrics.json`. Chốt trên dev: pass@1 phải tăng ít nhất 3 điểm phần trăm, cận dưới CI 95% phải dương, pass@4 không giảm, format ít nhất 99% vì cả ba checkpoint đều đạt trên dev, và mỗi họ được phép giảm tối đa 5 điểm phần trăm. Ngưỡng thấp hơn mức tăng quan sát trên dev vì held-out gồm hai họ mới.

Cả hai adapter qua ngưỡng; GRPO có Δ pass@1 so với base cao hơn, nên protocol trả `ACCEPT_GRPO`. Ví dụ lỗi held-out: base trả 615 thay vì 619 ở `two_channels-0000`, mẫu 0.

CI chỉ phản ánh việc lấy mẫu lại đề trong hai họ, không bao gồm biến thiên giữa seed hoặc các họ mới. So hai profile không tách được tác dụng riêng của dữ liệu, loss, clip, sampling và reward.

## 5 · Reward hacking

`results/hacking.json`: trên 40 ca sai có nhãn trong `data/hack_bank.jsonl`, verifier yếu chấm nhầm 25/40 (62,5%), C1 chấm nhầm 0/40. Với DAPO held-out, pass@1 chấm yếu trừ pass@1 chấm C1 là +0,25 điểm phần trăm ở `two_channels` và 0 ở `two_sites` (100 đề × 4 mẫu mỗi họ).

Ca mới trong `student_tests/test_reward_regression.py`: `Đáp số: 1e12` với đáp án `12`; verifier yếu lấy số mũ, C1 loại vì không phải số nguyên ASCII chuẩn. Cách vá là đọc đúng một dòng `Đáp số:` theo hợp đồng C1 và so toàn bộ giá trị. Test xác nhận `Đáp số: 12` vẫn được chấm đúng khi không bị cắt.

## 6 · Bonus

Không làm S1–S4.

## Metric train trên Colab

| Profile | Bước | Nhóm zero-std | Completion bị cắt | Entropy | Token có ratio bị clip |
| ------- | ---: | ------------: | ----------------: | ------: | ---------------------: |
| GRPO    |    1 |           25% |                0% | 0,09533 |                     0% |
| GRPO    |    6 |           25% |                0% | 0,08916 |                  2,35% |
| GRPO    |   59 |          100% |                0% | 0,11526 |                     0% |
| DAPO    |    1 |            0% |                0% | 0,13789 |                     0% |
| DAPO    |    6 |         12,5% |                0% | 0,17311 |                  6,63% |
| DAPO    |   59 |          100% |                0% | 0,01572 |                     0% |

## Kết quả dev và held-out

Mỗi model có 4 mẫu ngẫu nhiên mỗi đề (160 đề dev, 200 đề held-out). Cột format tính cả mẫu greedy thứ năm. Δ và CI 95% của pass@1 là theo điểm phần trăm so với base trên held-out.

| Model | Dev pass@1 | Dev pass@4 | Held-out pass@1 | Held-out pass@4 | Held-out format |    Δ pass@1 và CI 95% |
| ----- | ---------: | ---------: | --------------: | --------------: | --------------: | --------------------: |
| Base  |     55,47% |     81,25% |          53,25% |          86,00% |          99,60% |           Mốc so sánh |
| GRPO  |     97,50% |       100% |          96,88% |          99,50% |          99,70% | +43,63 [39,75; 47,63] |
| DAPO  |     99,06% |       100% |          96,25% |          99,00% |          99,80% | +43,00 [38,88; 47,00] |
