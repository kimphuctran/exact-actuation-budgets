# Ngân sách tác động điều khiển chính xác

[English](README.md) · [Français](README.fr.md) · [Nederlands](README.nl.md) · **Tiếng Việt**

Mã nghiên cứu điều khiển công nghiệp có giới hạn ngân sách, phép chiếu, kiểm tra hợp đồng và mô phỏng vòng kín ngoại tuyến.

**Bản thảo liên quan**

Kim Phuc Tran. *Exact actuation budgets for componentwise decay under interval state information*.

## Bảng kết quả

Sau khi tải hoặc sao chép kho mã, mở [bảng kết quả](docs/results-dashboard.html) trong trình duyệt. Trang hoạt động ngoại tuyến. Chọn **Tiếng Việt** trong trình đơn ở đầu trang.

![Bảng kết quả](docs/images/interface.webp)

Chi phí ghép cặp so với bài toán quy hoạch toàn phương trên mặt hoạt động. Hai mức tỷ lệ thông tin, hai kịch bản và 80 hạt giống ngẫu nhiên cho mỗi tổ hợp phương pháp, kịch bản và tỷ lệ. Mô phỏng không ghi nhận chu kỳ quét mất an toàn. Kết quả này không bảo đảm an toàn khi vận hành thực tế.

Trong 1.280 lượt thử chính sách có 153.600 chu kỳ quét, trong đó không ghi nhận chu kỳ mất an toàn.

## Tái lập kết quả

```bash
python -m pip install -r requirements.txt
python -m pip install matplotlib
python docs/plot_matched_trials.py
```

[Thử nghiệm ghép cặp](docs/images/matched-closed-loop.png) · [Thông tin đầy đủ](results/matched_closed_loop_trials.csv) · [Thông tin bên trong](results/interior_information/matched_closed_loop_trials.csv) · [Kiến trúc công nghiệp](figures/industrial_control_architecture.png)
