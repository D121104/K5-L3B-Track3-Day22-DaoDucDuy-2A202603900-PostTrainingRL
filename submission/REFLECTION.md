# Phản tư (reflection) Day 22

Câu hỏi / Trả lời

## 1 · Nhóm zero-std

Với 8 lượt Bernoulli độc lập, xác suất toàn đúng hoặc toàn sai là `0,95^8 + 0,05^8 ≈ 66,34%`. Với reward bằng nhau, mọi advantage bằng 0. Khi `beta=0`, nhóm này đóng góp gradient bằng 0.

`results/own/{grpo,dapo}_log.jsonl`: tỷ lệ bước 1 là 25% và 0%; bước 59 cả hai là 100% khi correctness và format đều bão hòa trên nhóm được sinh. Các nhóm train không có cùng p giả định 0,95.

## 2 · Format so với độ chính xác

Trên 800 completion ngẫu nhiên mỗi model trong `results/own/heldout.jsonl`, số đạt format C1 là 796 (base), 797 (GRPO) và 798 (DAPO). Độ chính xác trong số đạt format lần lượt là 426/796 (53,52%), 775/797 (97,24%) và 770/798 (96,49%).

Mẫu bị cắt có thể đúng format nhưng không được tính vào tử số. Phần tăng pass@1 chủ yếu đến từ tính đúng hơn, vì số mẫu đúng tăng mạnh trong khi số mẫu đạt format gần như không đổi.

## 3 · pass@1 và pass@4

Nếu một checkpoint luôn đúng ở nửa số đề và luôn sai ở nửa còn lại, cả hai chỉ số đều là 50%. Nếu checkpoint khác có xác suất đúng đều 40% trên các đề, pass@1 là 40% nhưng pass@4 kỳ vọng là `1 - 0,6^4 = 87,04%` khi các lượt độc lập.

Trên dev, DAPO hơn GRPO ở pass@1 (99,06% so với 97,50%) nhưng cả hai đều đạt pass@4 = 100% (`results/dev.json`). Trên held-out, GRPO nhỉnh hơn ở cả hai. Entropy train bước 59 của DAPO thấp hơn GRPO (0,01572 so với 0,11526, `results/own/{grpo,dapo}_log.jsonl`), nhưng đó là số đo trên rollout train, không đủ để quy chênh lệch pass@4 cho entropy.

## 4 · CI và cỡ mẫu

Trên held-out, Δ pass@1 DAPO − GRPO là −0,625 điểm phần trăm; CI 95% [−2,625; +1,125] chứa 0 (`results/metrics.json`). Với 200 đề độc lập và một chỉ báo đúng/sai, SE lớn nhất của một tỷ lệ là `sqrt(0,25/200) ≈ 3,54` điểm phần trăm.

Với so sánh ghép cặp, dùng `SD(chênh lệch theo đề)/sqrt(n)`. Giả sử SD bằng 0,5 và xấp xỉ chuẩn, cần `ceil((1,96 × 0,5 / 0,03)^2) = 1068` đề cho nửa bề rộng CI 95% không quá 3 điểm phần trăm. Đây không phải cỡ mẫu để đạt một mức power; cần ước lượng SD từ mẫu ghép cặp.

## 5 · Đối chứng

So GRPO với `configs/ablation/clip_higher.yaml` trên dev để chỉ đổi cận clip trên. Giữ dữ liệu, seed và decode; so chênh lệch pass@1 theo ID và xem `clip_ratio/region_mean` trong log. So sánh cả hai profile gốc chỉ cho biết tác động của cả gói thay đổi, không tách được từng thành phần.

## 6 · Báo động khi train bằng verifier yếu

Theo dõi chênh lệch pass@1 giữa verifier yếu và C1 trên cùng completion, cùng FPR trên ca sai có nhãn. FPR mẫu của verifier yếu là 25/40, C1 là 0/40 (`data/hack_bank.jsonl`, `tests/test_cp5_hacking.py`). Reward train có thể tăng vì model học đặt đúng số ở cuối chuỗi mà không giải đúng.

## 7 · Chọn RLVR, SFT hoặc DPO

RLVR hợp với tồn kho vì có đáp án số và bộ chấm tự động. SFT hợp với trích xuất thông tin hóa đơn khi có các cặp văn bản và trường đã gán nhãn. DPO hợp với hỗ trợ khách hàng khi có thể thu cặp câu trả lời được người đánh giá ưu tiên, nhưng khó viết bộ chấm đúng/sai cho mọi trường hợp.

## Khai báo AI

Dùng Kilo Code để đọc đề, chạy các lệnh kiểm tra, hỗ trợ triển khai code, viết test. Đối chiếu bằng test công khai, manifest, calibration, log train và completion thô của run Colab; chạy lại đánh giá held-out bằng protocol đã khóa.
