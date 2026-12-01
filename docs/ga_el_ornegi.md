# Genetik algoritma: elle çözülmüş örnek

Bu örnekteki her sayı `tests/test_ga_inputs.py` içindeki testlerle doğrulanır
(`test_hand_example_fitness`, `test_hand_example_one_generation`). Yani elle bulunan
sonuç ile kodun sonucu aynıdır.

## 1. Problem

Test edilen fonksiyon (`signals.py`'deki eşik mantığının küçük hâli):

```python
def classify(p, buy=0.55, sell=0.45):
    if not 0 <= sell < buy <= 1:
        raise ValueError("thresholds must satisfy 0 <= sell < buy <= 1")
    if p >= buy:
        return "buy"
    if p <= sell:
        return "sell"
    return "hold"
```

mutmut bu fonksiyondan **14 mutant** üretir. Örnekte kullanılanlar şunlar:

| # | Değişiklik | Hangi girdi öldürür? |
|---|---|---|
| 0 | `buy=1.55` (varsayılan) | her girdi (eşik kontrolü hata verir) |
| 1 | `sell=1.45` | her girdi |
| 2 | `if 0 <= sell < ...` (`not` silinmiş) | her girdi |
| 3 | `1 <= sell` | her girdi |
| 9 | `p > buy` | yalnızca **p = 0,55** |
| 10 | `"XXbuyXX"` | p ≥ 0,55 |
| 11 | `p < sell` | yalnızca **p = 0,45** |
| 12 | `"XXsellXX"` | p ≤ 0,45 |
| 13 | `"XXholdXX"` | 0,45 < p < 0,55 |

4–8 numaralı mutantlar yalnızca `p` değiştirilerek öldürülemez. 8 numaralı mutant
yalnızca hata mesajını değiştirir; biz istisnanın sınıfını karşılaştırdığımız için o
eşdeğer mutanttır.

## 2. Kodlama ve fitness

- **Birey:** tek bir gen, `p ∈ [0, 1]`, 2 basamağa yuvarlanır (0,55 tam olarak yakalanabilsin diye).
- **Beklenen değer (oracle):** orijinal fonksiyonun çıktısı. LLM'in tahminine gerek yoktur.
- **Fitness:** girdinin öldürdüğü mutant sayısı, yani çıktısı orijinalden farklı olan mutantlar.

## 3. Başlangıç popülasyonu ve fitness (elle)

| Birey | p | Orijinal çıktı | Öldürülen mutantlar | Fitness |
|---|---|---|---|---|
| A | 0,20 | sell | 0, 1, 2, 3, 12 | **5** |
| B | 0,50 | hold | 0, 1, 2, 3, 13 | **5** |
| C | 0,55 | buy | 0, 1, 2, 3, **9**, 10 | **6** |
| D | 0,90 | buy | 0, 1, 2, 3, 10 | **5** |

En iyi birey C oldu. Sınır değeri 0,55, `>=` ile `>` arasındaki farkı yakalayan tek girdi.

## 4. Bir nesil (elle)

Ayarlar: elitizm = 1, turnuva k = 2, çaprazlama olasılığı 0,7, mutasyon olasılığı 1,
σ = 0,1 · (1 − 0) = 0,1. Rastgele sayılar `random.Random(2)`'den, çağrıldıkları sırayla:

1. **Elitizm:** en iyi birey C (0,55) olduğu gibi kopyalanır → yeni popülasyon `[0,55]`.
2. **Ebeveyn 1 (turnuva):** `randrange(4)` → 0, 0 → A ile A yarışır → **A (0,20)**.
3. **Ebeveyn 2 (turnuva):** `randrange(4)` → 0, 2 → A(5) ile C(6) yarışır → **C (0,55)**.
4. **Çaprazlama?** `random()` = 0,8355 ≥ 0,7 → çaprazlama yok, çocuklar ebeveynlerin kopyası.
5. **Mutasyon, çocuk 1:** `random()` = 0,7360 < 1 → gürültü `gauss` = −0,0415 → 0,20 − 0,0415 = **0,1585**.
6. **Mutasyon, çocuk 2:** `random()` = 0,6059 < 1 → gürültü −0,0751 → 0,55 − 0,0751 = **0,4749**.
   → popülasyon `[0,55; 0,1585; 0,4749]`.
7. **İkinci çift:** turnuvalar `randrange(4)` → 0, 1 (A ve B eşit, ilk seçilen A kalır) → **A**;
   `randrange(4)` → 3, 3 → **D (0,90)**. `random()` = 0,8037 ≥ 0,7 → çaprazlama yok.
8. **Mutasyon:** `random()` = 0,8602 → gürültü −0,0963 → 0,20 − 0,0963 = **0,1037**.
   Popülasyon doldu (4 birey). D'nin çocuğu hesaplanır ama eklenmez.

**Yeni nesil:** `[0,55; 0,1585; 0,4749; 0,1037]`

En iyi birey (C) elitizmle korundu. C'nin çocuğu 0,4749 ise (yuvarlanınca 0,47) mutasyonla
iki eşiğin arasına ("hold") geçti ve **13 numaralı mutantı** öldürüyor. Bu, açgözlü aramanın
bir sonraki adımında önemli: C teste dönüştükten sonra fitness yalnızca **yeni** öldürülen
mutantları sayar (bkz. 5. bölüm). O zaman 0,47'nin fitness'ı 1 olur (13), 0,1585 ve
0,1037'nin fitness'ı da 1 olur (12).

## 5. Açgözlü test seti (`search_suite`)

Bir GA koşusunun en iyi girdisi teste dönüşür. Onun öldürdüğü mutantlar "öldü" diye
işaretlenir ve bir sonraki koşuda fitness = **yeni** öldürülen mutant sayısı olur. Bu, hiçbir
girdi yeni mutant öldüremeyene kadar sürer. Oyuncak fonksiyonda sonuç tipik olarak 3–4
testtir: 0,55, 0,45, aradaki bir değer (bazen bir de 0,1 gibi bir "sell" değeri). Bunlar
öldürülebilecek 9 mutantın hepsini öldürür (skor 9/14).

**Not (rapor için):** Sınır değerleri (0,55 gibi) GA'nın kendi başına bulması zordur,
çünkü 0,56'nın fitness'ı 0,55'e "yaklaştığını" söylemez (düz bir fitness yüzeyi). Bu yüzden
ilk popülasyon kaynak koddaki sabitlerle tohumlanır (`literal_constants`). Oyuncak
fonksiyonda 300 farklı seed ile denendi: tohumlamayla 300/300, tohumlamasız 272/300 koşu
öldürülebilir mutantların hepsini buldu.

## 6. Gerçek modüllerdeki ilk sonuçlar

Referans çözümle, LLM kullanılmadan, seed 0, 1 ve 2 ile ölçüldü. Seed 2'nin test dosyaları
gerçek mutmut ile de ölçüldü ve aynı skoru verdi (signals 0,861, indicators 0,838):

| Modül | Mutant | LLM + geri bildirim (gpt-4o-mini) | Yalnızca GA |
|---|---|---|---|
| signals.py | 36 | 0,76–0,79 | 0,81–0,86 (6–7 test) |
| indicators.py | 99 | 0,33–0,38 | 0,82–0,84 (10 test) |
