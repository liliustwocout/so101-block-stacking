# So bốn model xếp khối cho SO-101 trong mô phỏng

Tay robot SO-101 trong MuJoCo gắp khối vàng 3 × 3 × 3 cm đặt lên khối đỏ, chỉ nhìn bằng hai camera. Repo gồm code mô phỏng, code luyện và chấm bốn model, và kết quả từng cảnh.

Ba model đã công bố làm mốc so: [ACT](https://arxiv.org/abs/2304.13705), [LiteVA](https://arxiv.org/abs/2612.07734), [SmolVLA](https://arxiv.org/abs/2506.01844). Model thứ tư, **LiteVA một lần**, là bản tự sửa từ LiteVA: tính một lần ra cả đoạn 20 lệnh thay vì khử nhiễu 10 lần (`train_liteva_once.py`).

![Hai hình camera mà model nhận trong một cảnh](phan_tich/img/canh.jpg)

## Kết quả

Bốn model học cùng 1.500 bài mẫu, rồi tự lái trên cùng 200 cảnh chưa từng gặp (100101–100300). "Nhịp" là số lệnh được chạy trước khi nhìn lại, 10 lệnh là 1 giây.

| Model | Triệu tham số | Nhịp 10 | Nhịp được chọn | Điểm ở nhịp được chọn |
|---|---|---|---|---|
| ACT | 51,6 | 138/200 | 20 | **178/200** |
| LiteVA | 9,0 | 146/200 | 20 | 135/200 |
| SmolVLA | 450 | 137/200 | 10 | 137/200 |
| **LiteVA một lần** | **8,8** | **178/200** | 10 | **178/200** |

- Ở nhịp 10, LiteVA một lần hơn cả ba model kia (McNemar chính xác, p từ 4·10⁻⁵ trở xuống).
- So với ACT ở nhịp 20 thì ngang nhau, chưa hơn, nhưng nhỏ hơn gần 6 lần.

![Cảnh đạt theo nhịp nhìn lại](phan_tich/img/nhip.png)

Nhìn lại mỗi nửa giây (nhịp 5) thì cả bốn model đều kém nhất. LiteVA một lần tụt ít hơn ACT nhưng chưa hết: 53/60 cảnh ở nhịp 10, còn 41/60 ở nhịp 5.

**Giới hạn:** mỗi model mới luyện một lần, tất cả đo trong mô phỏng, chưa chạy trên robot thật. LiteVA một lần khác LiteVA ở ba chỗ đổi cùng lúc, nên chưa biết chỗ nào có ích.

## Cài đặt

Đã chạy trên Windows 11, Python 3.12, RTX 3050 Ti 4 GB.

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
$env:PYTHONUTF8 = 1
```

PyTorch cần bản CUDA hợp với card. Ghi video cần thêm `ffmpeg`.

## Chạy

```powershell
.venv\Scripts\python stack.py                                   # xem chương trình viết sẵn xếp khối
.venv\Scripts\python record.py --many 500 --push 3 --folder bai_mau_500_moi   # ghi bài mẫu suôn sẻ
.venv\Scripts\python trouble.py --many 1000                      # ghi bài tự sửa sau sự cố
.venv\Scripts\python hoc_san.py                                  # tải các phần học sẵn
.venv\Scripts\python train_liteva_once.py --measure              # đo bộ nhớ và tốc độ trước khi luyện
.venv\Scripts\python train_liteva_once.py --hours 11             # luyện, chạy lại là học tiếp
.venv\Scripts\python hesitate.py model_liteva_once\best --first 100101 --many 200 --again 10   # chấm 200 cảnh
.venv\Scripts\python live.py --help                              # lái với đúng thời gian nghĩ, đo độ giật
.venv\Scripts\python phan_tich\so.py                             # tính lại mọi số từ file chấm có sẵn
```

Bài mẫu (6,8 GB) và trọng số model không nằm trong repo vì quá nặng. `phan_tich\so.py` chạy được ngay, không cần hai thứ đó.

## Trong repo có gì

| Chỗ | Nội dung |
|---|---|
| `sim.py`, `arm.py`, `bench.py`, `camera.py`, `view.py` | robot, góc bàn, camera |
| `stack.py`, `bowl_to_box.py`, `eyes.py` | chương trình viết sẵn và phần tìm khối trong hình |
| `record.py`, `trouble.py` | ghi bài mẫu |
| `train_act.py`, `train_liteva.py`, `train_smolvla.py`, `train_liteva_once.py`, `lesson.py` | luyện bốn model |
| `score_act.py`, `score_model.py`, `hesitate.py`, `live.py`, `watch_model.py` | chấm, mổ xẻ chỗ hỏng, đo độ giật, xem model lái |
| `model_*/` | nhật ký luyện và kết quả từng cảnh của mỗi model (CSV) |
| `phan_tich/` | tính lại các số, vẽ hình, phép thử xê khối giữa chừng |
| `test_*.py` | bài kiểm tra, chạy bằng `python -m unittest` |

## Nguồn của người khác

- `va_model/`: code của tác giả [LiteVA](https://github.com/aitu-tech/LiteVA), giữ nguyên, giấy phép Apache 2.0 (`va_model/LICENSE`).
- `models/so101/`: mô hình robot SO-101 của The Robot Studio, giấy phép Apache 2.0 (`models/so101/LICENSE`).
