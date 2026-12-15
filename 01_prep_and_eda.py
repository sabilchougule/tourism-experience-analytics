from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

CANDIDATE_ROOTS = [
    SCRIPT_DIR,
    SCRIPT_DIR.parent,
    Path(r"D:\Project\Toursim Experience Analysis"),
]

FILE_ALIASES: dict[str, list[str]] = {
    "transaction": ["Transaction.xlsx", "Transactions.xlsx", "transaction.xlsx", "transactions.xlsx"],
    "user": ["User.xlsx", "Users.xlsx", "user.xlsx", "users.xlsx"],
    "city": ["City.xlsx", "Cities.xlsx", "city.xlsx", "cities.xlsx"],
    "country": ["Country.xlsx", "Countries.xlsx", "country.xlsx", "countries.xlsx"],
    "region": ["Region.xlsx", "Regions.xlsx", "region.xlsx", "regions.xlsx"],
    "continent": ["Continent.xlsx", "Continents.xlsx", "continent.xlsx", "continents.xlsx"],
    "item": ["Item.xlsx", "Items.xlsx", "Attraction.xlsx", "Attractions.xlsx", "item.xlsx"],
    "updated_item": ["Updated_Item.xlsx", "Updated Item.xlsx", "updated_item.xlsx", "Updated_Items.xlsx"],
    "type": ["Type.xlsx", "Types.xlsx", "AttractionType.xlsx", "Attraction_Type.xlsx", "type.xlsx"],
    "mode": ["Mode.xlsx", "Modes.xlsx", "VisitMode.xlsx", "Visit_Mode.xlsx", "mode.xlsx"],
}


def find_all_xlsx() -> list[Path]:
    found: dict[Path, None] = {}
    for root in CANDIDATE_ROOTS:
        if root.exists():
            for p in root.rglob("*.xlsx"):
                found[p.resolve()] = None
    return sorted(found.keys())


def locate_table_file(aliases: list[str], all_xlsx: list[Path]) -> Path | None:
    lower_aliases = [a.lower() for a in aliases]
    for alias in lower_aliases:
        for p in all_xlsx:
            if p.name.lower() == alias:
                return p
    return None


def load_all_sheets() -> dict[str, pd.DataFrame]:
    all_xlsx = find_all_xlsx()
    print(f"Discovered {len(all_xlsx)} .xlsx file(s):")
    for p in all_xlsx:
        print(f"  - {p}")
    print()

    dfs: dict[str, pd.DataFrame] = {}
    for key, aliases in FILE_ALIASES.items():
        path = locate_table_file(aliases, all_xlsx)
        if path is None:
            print(f"[WARN] Not found for '{key}' (tried: {aliases})")
            continue
        df = pd.read_excel(path)
        dfs[key] = df
        print(f"[OK] Loaded '{key:12s}' from {path.name:20s} | shape={df.shape} | cols={list(df.columns)}")

    return dfs


def merge_items(item_df: pd.DataFrame | None, updated_df: pd.DataFrame | None) -> pd.DataFrame:
    if item_df is None and updated_df is None:
        return pd.DataFrame()
    if item_df is None:
        return updated_df.copy()
    if updated_df is None:
        return item_df.copy()

    base = item_df.copy()
    upd = updated_df.copy()

    for df in (base, upd):
        if "AttractionId" in df.columns:
            df["AttractionId"] = pd.to_numeric(df["AttractionId"], errors="coerce").astype("Int64")

    if "AttractionId" in base.columns and "AttractionId" in upd.columns:
        # Keep all columns and prefer Updated_Item values where present; keep Item rows not in Updated_Item
        upd_indexed = upd.dropna(subset=["AttractionId"]).drop_duplicates(subset=["AttractionId"], keep="last").set_index("AttractionId")
        base_indexed = base.dropna(subset=["AttractionId"]).drop_duplicates(subset=["AttractionId"], keep="last").set_index("AttractionId")

        # Start with base rows, update matching AttractionIds with upd values, then append extra AttractionIds from upd
        merged_existing = upd_indexed.combine_first(base_indexed)
        extra_ids = upd_indexed.index.difference(base_indexed.index)
        if len(extra_ids) > 0:
            merged = pd.concat([merged_existing, upd_indexed.loc[extra_ids]], axis=0)
        else:
            merged = merged_existing

        return merged.reset_index()

    return pd.concat([base, upd], ignore_index=True).drop_duplicates()


def build_master_dataset(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    if "transaction" not in dfs:
        raise FileNotFoundError(
            "Transaction Excel file was not found. Make sure Transaction.xlsx is extracted inside your project/data folder."
        )

    tx = dfs["transaction"].copy()
    users = dfs.get("user", pd.DataFrame()).copy()
    cities = dfs.get("city", pd.DataFrame()).copy()
    countries = dfs.get("country", pd.DataFrame()).copy()
    regions = dfs.get("region", pd.DataFrame()).copy()
    continents = dfs.get("continent", pd.DataFrame()).copy()
    items = merge_items(dfs.get("item"), dfs.get("updated_item"))
    types = dfs.get("type", pd.DataFrame()).copy()
    modes = dfs.get("mode", pd.DataFrame()).copy()

    # Standardize ID columns where present
    for df in [tx, users, cities, countries, regions, continents, items, types, modes]:
        for col in df.columns:
            if col.endswith("Id"):
                converted = pd.to_numeric(df[col], errors="coerce")
                if converted.notna().any():
                    df[col] = converted.astype("Int64")

    # Join VisitMode label from Mode.xlsx
    if not modes.empty and "VisitModeId" in modes.columns and "VisitMode" in modes.columns:
        mode_lookup = modes[["VisitModeId", "VisitMode"]].drop_duplicates(subset=["VisitModeId"])
        if "VisitModeId" in tx.columns:
            tx = tx.merge(mode_lookup, on="VisitModeId", how="left")
        elif "VisitMode" in tx.columns:
            tx = tx.merge(
                mode_lookup.rename(columns={"VisitModeId": "VisitMode", "VisitMode": "VisitModeName"}),
                on="VisitMode",
                how="left",
            )

    # Join User info & User location hierarchy
    if not users.empty and "UserId" in tx.columns and "UserId" in users.columns:
        users = users.rename(
            columns={
                "ContinentId": "UserContinentId",
                "RegionId": "UserRegionId",
                "CountryId": "UserCountryId",
                "CityId": "UserCityId",
            }
        )
        tx = tx.merge(users.drop_duplicates(subset=["UserId"]), on="UserId", how="left")

    if not cities.empty and "UserCityId" in tx.columns and "CityId" in cities.columns:
        city_map = cities.rename(
            columns={"CityId": "UserCityId", "CityName": "UserCityName", "CountryId": "CityCountryId"}
        )
        tx = tx.merge(city_map.drop_duplicates(subset=["UserCityId"]), on="UserCityId", how="left")

    country_key = (
        "UserCountryId"
        if "UserCountryId" in tx.columns
        else ("CityCountryId" if "CityCountryId" in tx.columns else None)
    )
    if not countries.empty and country_key and "CountryId" in countries.columns:
        c_map = countries.rename(columns={"CountryId": country_key, "RegionId": "CountryRegionId"})
        tx = tx.merge(c_map.drop_duplicates(subset=[country_key]), on=country_key, how="left")

    region_key = (
        "UserRegionId"
        if "UserRegionId" in tx.columns
        else ("CountryRegionId" if "CountryRegionId" in tx.columns else None)
    )
    if not regions.empty and region_key and "RegionId" in regions.columns:
        r_map = regions.rename(columns={"RegionId": region_key, "ContinentId": "RegionContinentId"})
        tx = tx.merge(r_map.drop_duplicates(subset=[region_key]), on=region_key, how="left")

    continent_key = (
        "UserContinentId"
        if "UserContinentId" in tx.columns
        else ("RegionContinentId" if "RegionContinentId" in tx.columns else None)
    )
    if not continents.empty and continent_key and "ContinentId" in continents.columns:
        cont_map = continents.rename(columns={"ContinentId": continent_key})
        tx = tx.merge(cont_map.drop_duplicates(subset=[continent_key]), on=continent_key, how="left")

    # Join Attraction (Item) & Attraction Type
    if not items.empty and "AttractionId" in tx.columns and "AttractionId" in items.columns:
        item_renamed = items.rename(columns={"Attraction": "AttractionName"})
        tx = tx.merge(item_renamed.drop_duplicates(subset=["AttractionId"]), on="AttractionId", how="left")

    if not types.empty and "AttractionTypeId" in tx.columns and "AttractionTypeId" in types.columns:
        tx = tx.merge(types.drop_duplicates(subset=["AttractionTypeId"]), on="AttractionTypeId", how="left")

    # Join Attraction City name if available
    if not cities.empty and "AttractionCityId" in tx.columns and "CityId" in cities.columns:
        attr_city_map = cities[["CityId", "CityName"]].rename(
            columns={"CityId": "AttractionCityId", "CityName": "AttractionCityName"}
        )
        tx = tx.merge(attr_city_map.drop_duplicates(subset=["AttractionCityId"]), on="AttractionCityId", how="left")

    # Clean duplicates, rating range, and visit year/month
    tx = tx.drop_duplicates()
    if "Rating" in tx.columns:
        tx["Rating"] = pd.to_numeric(tx["Rating"], errors="coerce")
        tx = tx[tx["Rating"].between(1, 5, inclusive="both")].copy()

    if "VisitYear" in tx.columns and "VisitMonth" in tx.columns:
        tx["VisitYear"] = pd.to_numeric(tx["VisitYear"], errors="coerce").astype("Int64")
        tx["VisitMonth"] = pd.to_numeric(tx["VisitMonth"], errors="coerce").astype("Int64")
        tx = tx[tx["VisitMonth"].between(1, 12, inclusive="both") | tx["VisitMonth"].isna()].copy()

    return tx


def print_quick_eda(df: pd.DataFrame) -> None:
    print("\n=== MASTER DATASET SUMMARY ===")
    print(f"Shape: {df.shape}")
    print("Missing values (top 15):")
    missing = df.isna().sum()
    print(missing[missing > 0].sort_values(ascending=False).head(15))

    if "Rating" in df.columns:
        print("\nRating stats:", df["Rating"].describe().to_dict())

    for col in ["VisitModeName", "VisitMode", "AttractionType", "AttractionName", "Country"]:
        if col in df.columns:
            print(f"\nTop 5 in {col}:")
            print(df[col].astype(str).value_counts().head(5))


if __name__ == "__main__":
    out_dir = SCRIPT_DIR / "outputs"
    out_dir.mkdir(exist_ok=True)

    sheets = load_all_sheets()
    master = build_master_dataset(sheets)
    print_quick_eda(master)

    out_csv = out_dir / "cleaned_tourism_master.csv"
    master.to_csv(out_csv, index=False)
    print(f"\n[SAVED] Cleaned master dataset -> {out_csv}")