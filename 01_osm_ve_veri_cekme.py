"""
TÜBİTAK 2209-A | Gerçek OpenStreetMap (OSMnx) Verisi Çekme ve İşleme Betiği
===========================================================================
Bu betik doğrudan `osmnx` kütüphanesi aracılığıyla Overpass API üzerinden
Burdur pilot bölgesi ("Merkez, Burdur, Turkey" ve "Karamanlı, Burdur, Turkey")
için gerçek karayolu ağı, yerleşim yerleri ve enerji iletim hatları/trafoları
katmanlarını çeker, EPSG:32636 (UTM Zone 36N) koordinat sistemine dönüştürür,
`data/processed/` altına kaydeder, katman haritası ve çalıştırma kaydı üretir.
"""

import os
import sys
import time
import warnings
import osmnx as ox
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore")

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

# ---------------------------------------------------------------------------
# DİZİN VE OSMNX AYARLARI
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROC_DIR = os.path.join(BASE_DIR, "data", "processed")
OUT_DIR = os.path.join(BASE_DIR, "outputs")
CACHE_DIR = os.path.join(BASE_DIR, "cache")

os.makedirs(PROC_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(CACHE_DIR, exist_ok=True)

TARGET_CRS = "EPSG:32636"  # UTM Zone 36N
PILOT_PLACES = ["Merkez, Burdur, Turkey", "Karamanlı, Burdur, Turkey"]

# Overpass API zaman aşımı ve önbellek ayarları
ox.settings.use_cache = True
ox.settings.cache_folder = CACHE_DIR
ox.settings.requests_timeout = 180
ox.settings.overpass_rate_limit = False
ox.settings.log_console = True
if hasattr(ox.settings, "timeout"):
    ox.settings.timeout = 180

log_lines = []
def log(msg):
    print(msg)
    log_lines.append(msg)


def clean_gdf_for_gpkg(gdf):
    """GeoPackage yazımı için MultiIndex ve liste/dict sütunları temizler."""
    gdf_clean = gdf.reset_index().copy()
    for col in gdf_clean.columns:
        if col == "geometry":
            continue
        if gdf_clean[col].dtype == object:
            gdf_clean[col] = gdf_clean[col].apply(
                lambda v: ", ".join(map(str, v)) if isinstance(v, (list, tuple, set)) else (str(v) if isinstance(v, dict) else v)
            )
    return gdf_clean


def main():
    t_start = time.time()
    log("=" * 72)
    log("TÜBİTAK 2209-A | OSMNX İLE GERÇEK BURDUR VERİSİ ÇEKME RAPORU")
    log("=" * 72)
    log(f"Pilot Bölge Sorgusu : {PILOT_PLACES}")
    log(f"Hedef CRS           : {TARGET_CRS}")
    log(f"OSMnx Sürümü        : {ox.__version__}")
    log("use_cache=True, requests_timeout=180")

    # -----------------------------------------------------------------------
    # 1. GERÇEK KARAYOLU AĞI (drive, simplify=True)
    # -----------------------------------------------------------------------
    log("\n[1/4] Gerçek karayolu ağı OpenStreetMap'ten çekiliyor...")
    t0 = time.time()
    G_raw = ox.graph_from_place(PILOT_PLACES, network_type="drive", simplify=True)
    G_proj = ox.project_graph(G_raw, to_crs=TARGET_CRS)

    nodes_gdf, edges_gdf = ox.graph_to_gdfs(G_proj)
    graphml_path = os.path.join(PROC_DIR, "pilot_yol_agi.graphml")
    edges_gpkg_path = os.path.join(PROC_DIR, "pilot_yol_kenarlar.gpkg")

    ox.save_graphml(G_proj, filepath=graphml_path)
    clean_gdf_for_gpkg(edges_gdf).to_file(edges_gpkg_path, driver="GPKG")

    n_nodes = G_proj.number_of_nodes()
    n_edges = G_proj.number_of_edges()
    toplam_yol_km = edges_gdf["length"].sum() / 1000.0
    log(f"      -> Tamamlandı ({time.time() - t0:.1f} sn)")
    log(f"      -> Düğüm (node) sayısı     : {n_nodes:,}")
    log(f"      -> Yol segmenti (edge) sayısı: {n_edges:,}")
    log(f"      -> Toplam yol uzunluğu     : {toplam_yol_km:,.2f} km")
    log(f"      -> Kaydedildi: {os.path.relpath(graphml_path, BASE_DIR)}")
    log(f"      -> Kaydedildi: {os.path.relpath(edges_gpkg_path, BASE_DIR)}")

    # -----------------------------------------------------------------------
    # 2. YERLEŞİM YERLERİ (city, town, village)
    # -----------------------------------------------------------------------
    log("\n[2/4] Yerleşim yerleri (city, town, village) çekiliyor...")
    t0 = time.time()
    yerlesimler_raw = ox.features_from_place(
        PILOT_PLACES,
        tags={"place": ["city", "town", "village"]}
    )
    yerlesimler_proj = yerlesimler_raw.to_crs(TARGET_CRS)
    yerlesimler_gpkg_path = os.path.join(PROC_DIR, "pilot_yerlesimler.gpkg")
    clean_gdf_for_gpkg(yerlesimler_proj).to_file(yerlesimler_gpkg_path, driver="GPKG")

    n_yerlesim = len(yerlesimler_proj)
    log(f"      -> Tamamlandı ({time.time() - t0:.1f} sn)")
    log(f"      -> Yerleşim kayıt sayısı   : {n_yerlesim:,}")
    if "place" in yerlesimler_proj.columns:
        dagilim = yerlesimler_proj["place"].value_counts().to_dict()
        log(f"      -> Tür dağılımı            : {dagilim}")
    log(f"      -> Kaydedildi: {os.path.relpath(yerlesimler_gpkg_path, BASE_DIR)}")

    # -----------------------------------------------------------------------
    # 3. ENERJİ İLETİM HATLARI VE TRAFOLAR (line, minor_line, substation)
    # -----------------------------------------------------------------------
    log("\n[3/4] Enerji iletim hatları ve trafolar çekiliyor...")
    t0 = time.time()
    enerji_raw = ox.features_from_place(
        PILOT_PLACES,
        tags={"power": ["line", "minor_line", "substation"]}
    )
    enerji_proj = enerji_raw.to_crs(TARGET_CRS)
    enerji_gpkg_path = os.path.join(PROC_DIR, "pilot_enerji_hatlari.gpkg")
    clean_gdf_for_gpkg(enerji_proj).to_file(enerji_gpkg_path, driver="GPKG")

    n_enerji = len(enerji_proj)
    log(f"      -> Tamamlandı ({time.time() - t0:.1f} sn)")
    log(f"      -> Enerji/trafo kayıt sayısı: {n_enerji:,}")
    if "power" in enerji_proj.columns:
        dagilim_e = enerji_proj["power"].value_counts().to_dict()
        log(f"      -> Güç altyapı dağılımı    : {dagilim_e}")
    log(f"      -> Kaydedildi: {os.path.relpath(enerji_gpkg_path, BASE_DIR)}")

    # -----------------------------------------------------------------------
    # 4. KATMAN HARİTASI GÖRSELLEŞTİRME (200 DPI)
    # -----------------------------------------------------------------------
    log("\n[4/4] Katman haritası çizdiriliyor (200 DPI)...")
    fig, ax = plt.subplots(figsize=(12, 10))

    # Pilot sınırlar
    try:
        pilot_sinir = ox.geocode_to_gdf(PILOT_PLACES).to_crs(TARGET_CRS)
        pilot_sinir.boundary.plot(ax=ax, color="#2c3e50", linewidth=1.2, linestyle="--", alpha=0.8)
    except Exception:
        pass

    # Yol ağı
    edges_gdf.plot(ax=ax, color="#7f8c8d", linewidth=0.5, alpha=0.65, zorder=2)

    # Enerji hatları ve trafolar
    if "power" in enerji_proj.columns:
        hatlar = enerji_proj[enerji_proj["power"].isin(["line", "minor_line"])]
        trafolar = enerji_proj[enerji_proj["power"] == "substation"]
        if len(hatlar) > 0:
            hatlar.plot(ax=ax, color="#e67e22", linewidth=1.4, alpha=0.85, zorder=3)
        if len(trafolar) > 0:
            trafolar_pt = trafolar.copy()
            trafolar_pt["geometry"] = trafolar_pt.geometry.centroid
            trafolar_pt.plot(ax=ax, color="#d35400", marker="s", markersize=45, edgecolor="black", linewidth=0.6, zorder=4)
    else:
        enerji_proj.plot(ax=ax, color="#e67e22", linewidth=1.2, zorder=3)

    # Yerleşim yerleri (nokta veya poligon merkezi)
    yerlesim_pt = yerlesimler_proj.copy()
    yerlesim_pt["geometry"] = yerlesim_pt.geometry.centroid
    yerlesim_pt.plot(ax=ax, color="#c0392b", marker="o", markersize=28, edgecolor="white", linewidth=0.6, zorder=5)

    # Önemli yerleşim etiketleri (city, town)
    if "name" in yerlesim_pt.columns and "place" in yerlesim_pt.columns:
        etiketlenecek = yerlesim_pt[yerlesim_pt["place"].isin(["city", "town"])]
        for _, row in etiketlenecek.iterrows():
            if isinstance(row["name"], str):
                ax.annotate(
                    row["name"],
                    xy=(row.geometry.x, row.geometry.y),
                    xytext=(4, 4),
                    textcoords="offset points",
                    fontsize=8.5,
                    fontweight="bold",
                    color="#1a252f",
                    bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.75),
                    zorder=6,
                )

    # Lejant
    handles = [
        mlines.Line2D([], [], color="#7f8c8d", linewidth=1.5, label=f"Karayolu Ağı ({n_edges:,} segment)"),
        mlines.Line2D([], [], color="#e67e22", linewidth=1.8, label=f"Enerji Hatları / Trafolar ({n_enerji:,} kayıt)"),
        mlines.Line2D([], [], color="#c0392b", marker="o", linestyle="None", markersize=7, label=f"Yerleşimler ({n_yerlesim:,} kayıt)"),
        mpatches.Patch(facecolor="none", edgecolor="#2c3e50", linestyle="--", label="Pilot İlçe Sınırları (Merkez & Karamanlı)"),
    ]
    ax.legend(handles=handles, loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax.set_title(
        "Burdur Pilot Bölgesi (Merkez & Karamanlı) - Gerçek OSMnx Katman Haritası\n"
        f"Koordinat Sistemi: {TARGET_CRS} (UTM Zone 36N)",
        fontsize=12,
        fontweight="bold",
        pad=12,
    )
    ax.set_xlabel("Doğu (Easting, m)")
    ax.set_ylabel("Kuzey (Northing, m)")
    ax.grid(True, linestyle=":", alpha=0.4)

    map_path = os.path.join(OUT_DIR, "burdur_osmnx_katman_haritasi.png")
    plt.savefig(map_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    log(f"      -> Harita kaydedildi: {os.path.relpath(map_path, BASE_DIR)}")

    # -----------------------------------------------------------------------
    # 5. ÇALIŞTIRMA KAYDI RAPORU
    # -----------------------------------------------------------------------
    log("\n" + "=" * 72)
    log(f"TÜM GERÇEK OSMNX VERİ ÇEKME ADIMLARI HATASIZ TAMAMLANDI ({time.time() - t_start:.1f} sn)")
    log("=" * 72)

    kayit_path = os.path.join(OUT_DIR, "calistirma_kaydi.txt")
    with open(kayit_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"\nÇalıştırma kaydı yazıldı: {kayit_path}")


if __name__ == "__main__":
    main()
