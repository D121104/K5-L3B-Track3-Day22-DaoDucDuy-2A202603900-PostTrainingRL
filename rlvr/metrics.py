"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
from collections.abc import Sequence
from math import comb, isfinite
from random import Random
from statistics import mean


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_name(value):
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not all(map(_is_int, (n, c, k))) or not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Expected integers with 1 <= k <= n and 0 <= c <= n.")
    if n - c < k:
        return 1.0
    total = comb(n, k)
    return (total - comb(n - c, k)) / total


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(data, dict) for data in (a, b, families)):
        raise ValueError("Expected three dictionaries keyed by ID.")
    if not a or a.keys() != b.keys() or a.keys() != families.keys() or not all(map(_is_name, a)):
        raise ValueError("Expected the same nonempty set of nonempty string IDs.")
    if not all(map(_is_name, families.values())):
        raise ValueError("Expected nonempty string family names.")
    if not _is_int(iters) or iters < 1 or not _is_int(seed):
        raise ValueError("Expected a positive integer iters and an integer seed.")
    for scores in (a, b):
        if not all(_is_int(x) or (isinstance(x, float) and isfinite(x)) for x in scores.values()):
            raise ValueError("Expected finite numeric scores.")

    by_family = defaultdict(list)
    for task_id in sorted(a):
        by_family[families[task_id]].append(a[task_id] - b[task_id])
    strata = [by_family[name] for name in sorted(by_family)]
    estimate = float(mean(delta for group in strata for delta in group))

    rng = Random(seed)
    draws = sorted(
        float(mean(group[rng.randrange(len(group))] for group in strata for _ in group))
        for _ in range(iters)
    )
    # Exact zero-based nearest ranks for 1/40 and 39/40.
    return estimate, draws[(iters - 1) // 40], draws[(39 * iters - 1) // 40]


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("Expected a list of scored rows.")
    if (not isinstance(k_list, Sequence) or isinstance(k_list, (str, bytes, bytearray))
            or not all(_is_int(k) and k > 0 for k in k_list) or len(set(k_list)) != len(k_list)):
        raise ValueError("Expected a sequence of distinct positive integers for k_list.")

    checkpoints = defaultdict(lambda: defaultdict(list))
    for index, row in enumerate(rows):
        if (not isinstance(row, dict)
                or not all(_is_name(row.get(key)) for key in ("checkpoint", "family", "id"))
                or not all(isinstance(row.get(key), bool) for key in ("greedy", "formatted", "truncated"))
                or not all(_is_int(row.get(key)) and row[key] >= 0 for key in ("sample_idx", "length"))
                or not _is_int(row.get("correct")) or row["correct"] not in (0, 1)):
            raise ValueError(f"Invalid scored row at index {index}.")
        checkpoints[row["checkpoint"]][row["id"]].append(row)

    def aggregate(groups):
        sampled = [[row for row in group if not row["greedy"]] for group in groups]
        counts = [(len(group), sum(row["correct"] for row in group)) for group in sampled]
        all_rows = [row for group in groups for row in group]
        return {
            **{f"pass_at_{k}": mean(pass_at_k(n, c, k) for n, c in counts) for k in k_list},
            "greedy_accuracy": float(mean(row["correct"] for row in all_rows if row["greedy"])),
            "format_rate": float(mean(row["formatted"] for row in all_rows)),
            "truncation_rate": float(mean(row["truncated"] for row in all_rows)),
            "mean_length": float(mean(row["length"] for row in all_rows)),
        }

    result = {}
    min_samples = max(k_list, default=1)
    for checkpoint, groups in sorted(checkpoints.items()):
        by_family = defaultdict(list)
        for task_id, group in groups.items():
            family = group[0]["family"]
            if (any(row["family"] != family for row in group)
                    or len({row["sample_idx"] for row in group}) != len(group)
                    or sum(row["greedy"] for row in group) != 1
                    or len(group) - 1 < min_samples):
                raise ValueError(f"Invalid completion group for checkpoint {checkpoint!r}, ID {task_id!r}.")
            by_family[family].append(group)
        result[checkpoint] = aggregate(groups.values()) | {
            "by_family": {family: aggregate(by_family[family]) for family in sorted(by_family)},
        }
    return result
