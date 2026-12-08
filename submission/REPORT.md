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

### S1 · Train bằng verifier yếu

Hai run dùng cùng revision, tập train GRPO và seed 22 trên Colab Tesla T4, FP16, mỗi run 60 bước. GRPO gốc mất 1.060 giây; run `weak` mất 970 giây. Nguồn: `results/own/manifest.json` và `results/extra-weak/run/manifest.json`.

Chấm lại cả hai tập rollout bằng cùng verifier C1, có xét cờ `truncated`: GRPO gốc đúng 858/960 mẫu (89,38%), run `weak` đúng 847/960 mẫu (88,23%), thấp hơn 1,15 điểm phần trăm. Mỗi tập gồm 30 lượt sinh rollout; đây là số liệu trong lúc train, không phải độ chính xác trên một tập đánh giá chung. Nguồn: `results/own/grpo_rollouts.jsonl` và `results/extra-weak/run/weak_rollouts.jsonl`.

Trên cùng 40 ca sai có nhãn trong `data/hack_bank.jsonl`, FPR của verifier yếu là 25/40 (62,5%), còn C1 là 0/40. Đây là FPR của bộ chấm, không phải tỷ lệ trả lời sai của model. Hai run dùng thang reward khác nhau nên không so trực tiếp reward trung bình.

### S2 · Đối chứng Dynamic Sampling

`configs/ablation/online_sampling.yaml` giữ objective và tập train GRPO, chỉ bật Dynamic Sampling. Run dùng seed 22 và hoàn tất 60 bước trong 1.551 giây, so với 1.060 giây của GRPO gốc trên cùng loại GPU. Nguồn: `results/abl_online_sampling/run/manifest.json`.

Trong 30 batch rollout, GRPO gốc sinh 120 nhóm và không lọc hay sinh bù. Run ablation sinh 271 nhóm: 120 nhóm ở vòng đầu và 151 nhóm sinh thêm. Batch cuối giữ 120 nhóm và loại 151 nhóm. Trong 120 nhóm được giữ, 66 nhóm có tín hiệu (34 nhóm đến từ vòng sinh thêm) và 54 nhóm zero-std được dùng để lấp batch. Các số đếm lấy từ `train.grpo.dynamic_sampling` trong manifest ablation; không dùng held-out để so hai run.

### S3 · Verifier JSON

`submission/stretch/json_verifier.py` chỉ chấm đúng khi `net_quantity` là số nguyên và khớp đáp án. Parser kiểm tra khóa trùng trước khi tạo dictionary để giá trị sau không thể ghi đè giá trị trước. `test_bonus.py` kiểm tra đầu ra đúng, khóa trùng, `true`/`false`, đáp án sai và completion bị cắt.

### S4 · Dr. GRPO

`submission/stretch/dr_grpo.py` dùng cùng loss có clipping cho từng token như GRPO, nhưng chia tổng loss của các token có `mask=1` cho `B × L_max`. Với hai completion dài 1 và 2 token, advantage lần lượt `+1` và `−1`, ratio bằng 1 và `L_max = 3`, loss là `(-1 + 1 + 1) / (2 × 3) = 1/6`. Test kiểm tra kết quả không đổi khi thêm padding có `mask=0`, và kiểm tra clipping khi ratio vượt cận trên.

S3 và S4 chạy trên CPU, không train hay đánh giá lại model. Lệnh `.venv/bin/python -m pytest -q submission/stretch/test_bonus.py` cho kết quả 16 test đạt.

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
