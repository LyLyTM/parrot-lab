# parrot-lab

Phòng thí nghiệm exact quy mô nhỏ về **kiểm thử độ bền hợp thành theo mặt Pareto** (compositional perturbation testing), dựa trên bài báo *Parrot: Pareto-Guided Search for Compositional Perturbation Testing of Deep Learning Systems* (Arif, Hartung, Botoeva, Koliousis; arXiv:2612.41227, nộp 24/12/2026, https://arxiv.org/abs/2612.41227). Lab chỉ đọc abstract nên không tái lập benchmark/thuật toán gốc; mọi số liệu dưới đây là tính toán exact của lab trên mô hình tổng hợp tự hình thức hoá, bằng thư viện chuẩn Python thuần (`Fraction`).

## Mô hình

- Cấu hình nhiễu: mỗi loại trong `n` loại perturbation nhận mức `0/1/2` (tắt/nhẹ/mạnh) → `3^n` cấu hình; mặc định `n=5`, 243 cấu hình.
- Hai mục tiêu cùng cực đại, đều là số hữu tỉ exact: **suy giảm hiệu năng** `D` và **độ trung thực** `F = 1 − loss`. Mỗi mục tiêu = tổng đóng góp từng loại + tương tác cặp (hiệp lực/đối kháng khi nhiều corruption cùng xuất hiện), cắt tại `[0,1]`. Có sẵn metric trung thực thứ hai trên cùng cấu hình (bài báo dùng hai metric mỗi benchmark).
- Vì không gian nhỏ, **mặt Pareto thật tính được bằng census toàn bộ** — đó là oracle để chấm mọi chiến lược tìm kiếm theo ngân sách đánh giá: recall cấu hình thuộc mặt thật, tỉ lệ hypervolume exact (cả ref `(0,0)` lẫn ref nadir của mặt thật), và chi phí không gian (số cấu hình đã đánh giá / 243; đánh giá lặp lại được cache miễn phí).
- Chiến lược: `random`, `scalar-greedy` (leo đồi 21 trọng số `w·D+(1−w)·F`, cache dùng chung), `pareto-local` (mở rộng lân cận của archive không bị trội, restart), `nsga2` rút gọn (nondominated sort + crowding + tournament + crossover đều + mutation; pop 16, mutation 0,15 — chọn trên seed riêng, benchmark chạy seed held-out 1000+).

Kết quả của bài báo (khẳng định/số liệu của tác giả, lab không tái lập): trên 4 benchmark vision/ngôn ngữ/code, Parrot với NSGA-II đạt recall mặt Pareto trung bình 98–100% với chi phí không gian 49–78%; truy vấn cấu trúc (structural queries) lộ mặt Pareto cục bộ chứa cấu hình bị trội toàn cục, tái dùng đánh giá cũ.

## Cách chạy

```bash
python3 -m unittest discover -s tests   # 19 test, ~2 giây
python3 -m benchmarks.bench             # 10 bảng, ~67 giây
```

## Phát hiện chính

- **Mặt Pareto thật chỉ ~10% không gian nhưng phần lớn là điểm "unsupported".** Census 243 cấu hình: mặt thật trung bình 26,3 cấu hình (tương tác cặp mức 0,5); tắt tương tác mặt co còn 21,4, tăng tương tác lên 1,0 mặt 25,3 nhưng tỉ lệ điểm unsupported — điểm không trọng số tuyến tính nào trả về được, kiểm chứng exact bằng nội suy dây cung — tăng 51,5% → 63,8% → 66,6%. Tương tác hợp thành chính là thứ làm mặt Pareto lõm và scalar hoá mù.
- **Scalar-greedy nhanh nhất nhưng bão hoà dưới trần cứng.** Ở ngân sách 48 đánh giá (20% không gian) recall 0,686 so NSGA-II 0,285 và random 0,207; ở 96 đánh giá recall 0,877 chỉ tốn 32,2% không gian (leo đồi tự dừng). Nhưng ngân sách vô hạn cũng chỉ đạt recall trần 0,877 với 79,0/243 đánh giá, và chỉ 17/30 instance chạm recall 0,90: phần mặt còn thiếu không bao giờ được ghé thăm, chủ yếu là điểm unsupported. Hypervolume nadir vẫn 0,995 ở trần đó — **hypervolume gần hoàn hảo che giấu 12% mặt bị mất**.
- **NSGA-II và Pareto-local-search cần ~55–66% không gian để recall >0,95 trong mô hình này.** Ngân sách 160: NSGA-II recall 0,961 (space 0,658), pareto-local 0,958 chỉ tốn space 0,548 vì archive tự đóng cục bộ rồi dừng; ngân sách trung vị để recall ≥0,90: pareto-local 120 (49% không gian), NSGA-II 144 (59%), random phải quét gần như toàn bộ (243), scalar-greedy 80 nhưng chỉ thành công 17/30 instance. Cùng cỡ chi phí không gian 49–78% mà bài báo báo cáo cho recall 98–100% trên benchmark thật — mô hình đồ chơi này khó hơn ở recall tuyệt đối, nhưng thứ tự chiến lược và đánh đổi recall/space cùng hình dạng.
- **Ở ngân sách nhỏ, hypervolume ref `(0,0)` gây hiểu lầm.** Random 24 đánh giá đã có hv(0,0) 0,861 dù recall chỉ 0,107; scalar-greedy cùng ngân sách recall 0,362 nhưng hv(0,0) chỉ 0,631 vì leo đồi từ cấu hình 0 chưa chạm vùng suy giảm cao. Ref nadir phân biệt tốt hơn (0,849 so 0,729) nhưng vẫn nén khoảng cách recall gấp ba thành chênh lệch 0,12.
- **Mặt cục bộ thật sự chứa cấu hình bị trội toàn cục.** Truy vấn cấu trúc "loại 0 tắt": mặt cục bộ 17,7 cấu hình, 8,7 trong đó (49,2%) bị trội toàn cục; "loại 0 mạnh" 50,1% bị trội toàn cục; "tối đa 2 loại hoạt động" 29,2%; ngược lại "ít nhất 3 loại hoạt động" chỉ 7,1%. Cấu hình mặt thật trung bình dùng 3,34/5 loại, 1,76 loại ở mức mạnh.
- **Chọn metric trung thực đổi gần hết mặt Pareto.** Hai metric trên cùng cấu hình: Jaccard hai mặt chỉ 0,261 — 10,3 cấu hình chung, ~16 cấu hình riêng mỗi metric. Tối ưu theo một metric (kiểu SSIM) phần lớn bị trội theo metric còn lại (kiểu KID): báo cáo một mặt Pareto duy nhất mà không nêu metric là thiếu thông tin quyết định.
- **Tái dùng đánh giá tiết kiệm lớn.** Scalar-greedy 21 trọng số: cache dùng chung 79,0 đánh giá so 633,1 nếu mỗi trọng số chạy tươi (tiết kiệm 88%). Sau một lượt NSGA-II ngân sách 96, trả lời exact truy vấn cục bộ "loại 0 tắt" chỉ cần thêm 47,6/81 đánh giá của không gian con.
- **Mặt thưa dần theo số loại nhiễu, tìm kiếm dễ dần theo tỉ lệ không gian.** `n=4→7`: mặt 17,4/81 (21,5%) → 41,5/2187 (1,9%), unsupported 53,4% → 71,5%, nhưng NSGA-II ở 40% không gian recall tăng 0,459 → 0,984. Phủ epsilon của mặt thật: eps 0,02 cần 11,4 điểm (46,6% mặt), eps 0,05 cần 6,2 điểm (25,1%).

## Giới hạn

- Cảnh quan là tổng hợp (hệ số hữu tỉ sinh theo seed, tương tác cặp), không phải mô hình học sâu thật; định nghĩa recall/space của lab tự đặt, không khẳng định trùng định nghĩa Coverage/Space của bài báo (cần toàn văn để đối chiếu).
- Scalar-greedy hưởng lợi từ tính trơn/cộng tính của cảnh quan này; trên không gian nhiễu thật rời rạc, leo đồi lân cận có thể kém hơn nhiều. Kết luận bền là cơ chế: điểm unsupported đặt trần cho scalar hoá, hypervolume che mất recall, metric trung thực đổi mặt, mặt cục bộ chứa cấu hình bị trội toàn cục.
- NSGA-II ở đây là bản rút gọn (không ràng buộc, không surrogate); tham số chọn trên seed tách riêng nhưng vẫn cùng họ instance.

## English summary

Exact small-space laboratory for Pareto-guided compositional perturbation testing (Parrot, Arif–Hartung–Botoeva–Koliousis, arXiv:2612.41227; abstract only read, benchmarks not reproduced). Five perturbation types at levels 0/1/2 give 243 configurations with exact rational degradation and fidelity objectives (per-type terms plus pairwise interactions), so the true Pareto front is a census oracle and every search strategy is scored by config recall, exact hypervolume ratio, and space cost under an evaluation budget. Findings: the true front is ~26 configs, 52–67% of its points are unsupported (unreachable by any weighted sum, verified exactly), and pairwise interaction is what makes the front concave; scalar-greedy hill-climbing leads early (recall 0.686 at 20% space vs NSGA-II 0.285) but saturates at a hard 0.877 ceiling using 32.5% of the space, reaching recall 0.90 on only 17/30 instances, while its nadir hypervolume still reads 0.995; NSGA-II and Pareto local search exceed 0.95 recall at 55–66% space, the same space band the paper reports for 98–100% recall on real benchmarks; local structural-query fronts are ~50% globally dominated configs; switching the fidelity metric changes most of the front (Jaccard 0.261); shared evaluation caches save 88% of scalarisation evaluations. Standard library only; 19 tests, 10 benchmark tables.

## Giấy phép

MIT.
