# Threshold Estimation

Bu klasor, `ear_id` bazli `hearing threshold` tahmini icin ayrildi.

Tanım:
- Bir kulak icin `Wave V` tespit edilen en dusuk dB seviyesi `hearing threshold` olarak alinacak.
- Ornek: `100/80/60/50/40 dB` seviyelerinde `Wave V var`, `30 dB` ve altinda `yok` ise threshold `40 dB`.

Calisma sirasi:
1. `ear_id + intensity` seviyesinde veriyi tek satira indir.
2. Her kulak icin threshold etiketini uret.
3. Tek-sinyal senaryosu icin her kulagin en yuksek dB kaydindan threshold veri seti kur.
4. Kulak ici tutarsizliklari ve monotonicity bozulmalarini incele.
5. Single-signal threshold modeli kur.
6. Threshold tahminini `Wave V existence` ve `latency` ciktilariyla tutarli hale getir.

Notebooklar:
- `notebooks/01_build_threshold_dataset.ipynb`
- `notebooks/02_build_single_signal_threshold_dataset.ipynb`
  - her kulak icin en yuksek dB sinyalini secer
- `notebooks/03_train_01_threshold_model.ipynb`
  - ilk tek-sinyal threshold modelini egitir
