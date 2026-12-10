"""BIST 30 constituents published by Borsa Istanbul for 2026-12-04."""

BIST30_AS_OF = "2026-12-04"
BIST30_SOURCE_URL = "https://www.borsaistanbul.com/datum/hisse_endeks_ds.csv"
BIST30_REVIEW_URL = (
    "https://www.borsaistanbul.com/duyuru/15598/"
    "bist-pay-endeksleri-donemsel-degisiklikleri"
)

BIST30 = (
    ("AEFES", "Anadolu Efes"),
    ("AKBNK", "Akbank"),
    ("ASELS", "Aselsan"),
    ("ASTOR", "Astor Enerji"),
    ("BIMAS", "BİM Mağazalar"),
    ("EKGYO", "Emlak Konut GYO"),
    ("ENKAI", "Enka İnşaat"),
    ("EREGL", "Ereğli Demir ve Çelik"),
    ("FROTO", "Ford Otosan"),
    ("GARAN", "Garanti BBVA"),
    ("GUBRF", "Gübre Fabrikaları"),
    ("ISCTR", "Türkiye İş Bankası (C)"),
    ("KCHOL", "Koç Holding"),
    ("KRDMD", "Kardemir (D)"),
    ("MGROS", "Migros"),
    ("PETKM", "Petkim"),
    ("PGSUS", "Pegasus"),
    ("SAHOL", "Sabancı Holding"),
    ("SASA", "Sasa Polyester"),
    ("SISE", "Şişecam"),
    ("TAVHL", "TAV Havalimanları"),
    ("TCELL", "Turkcell"),
    ("THYAO", "Türk Hava Yolları"),
    ("TOASO", "Tofaş"),
    ("TRALT", "Türk Altın İşletmeleri"),
    ("TRMET", "TR Anadolu Metal Madencilik"),
    ("TTKOM", "Türk Telekom"),
    ("TUPRS", "Tüpraş"),
    ("VAKBN", "VakıfBank"),
    ("YKBNK", "Yapı ve Kredi Bankası"),
)

BIST30_SYMBOLS = tuple(symbol for symbol, _ in BIST30)
BIST30_NAMES = dict(BIST30)
