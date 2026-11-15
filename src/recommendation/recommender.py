import pandas as pd
import numpy as np
from typing import List, Dict, Optional
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

class HospitalRecommender:
    """
    Proximity and capability based recommendation engine using the 
    Comprehensive Bangalore Hospital Directory (80+ categorized healthcare facilities).
    Uses the Haversine Great-Circle distance metric with a 2x capability weighting
    multiplier for matching specialist persona affinities.
    """
    
    def __init__(self, csv_path: Optional[str] = None):
        if csv_path is None:
            raw_path = Path(__file__).parents[2] / "data" / "raw" / "hospitals" / "bangalore_hospitals_comprehensive.csv"
            processed_path = Path(__file__).parents[2] / "data" / "processed" / "hospitals" / "bangalore_hospitals_comprehensive.csv"
            fallback_path = Path(__file__).parents[2] / "data" / "raw" / "hospitals" / "bangalore_hospitals.csv"
            
            if raw_path.exists():
                csv_path = str(raw_path)
            elif processed_path.exists():
                csv_path = str(processed_path)
            else:
                csv_path = str(fallback_path)
        
        self.csv_path = csv_path
        self.df = None
        self.load_data()

    def load_data(self):
        """Load and preprocess the hospital directory CSV."""
        try:
            self.df = pd.read_csv(self.csv_path)
            
            # Standardize column names
            self.df.columns = [c.strip() for c in self.df.columns]
            
            # Ensure Latitude and Longitude are numeric
            lat_col = "Latitude" if "Latitude" in self.df.columns else "lat"
            lon_col = "Longitude" if "Longitude" in self.df.columns else "lon"
            
            if "Location_Coordinates" in self.df.columns and lat_col not in self.df.columns:
                coords = self.df["Location_Coordinates"].str.split(",", expand=True)
                self.df["Latitude"] = pd.to_numeric(coords[0], errors='coerce')
                self.df["Longitude"] = pd.to_numeric(coords[1], errors='coerce')
                lat_col, lon_col = "Latitude", "Longitude"

            self.df["lat"] = pd.to_numeric(self.df[lat_col], errors='coerce')
            self.df["lon"] = pd.to_numeric(self.df[lon_col], errors='coerce')
            self.df = self.df.dropna(subset=["lat", "lon"])
            
            logger.info(f"Loaded {len(self.df)} hospitals from {self.csv_path}.")
        except Exception as e:
            logger.error(f"Error loading hospital directory: {e}")
            self.df = pd.DataFrame()

    @staticmethod
    def calculate_distance(lat1: float, lon1: float, lat2, lon2):
        """
        Calculate Haversine great-circle distance in kilometers.
        Citation: Sinnott RW. Virtues of the Haversine. Sky and Telescope, 1984; 68(2): 159.
        """
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat / 2.0)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0)**2
        c = 2.0 * np.arcsin(np.sqrt(a))
        r = 6371.0088  # Mean Earth radius in km (WGS-84)
        return c * r

    def get_recommendations(
        self,
        user_lat: float = 12.9716,
        user_lon: float = 77.5946,
        persona: Optional[str] = None,
        disease_category: Optional[str] = None,
        top_k: int = 3
    ) -> List[Dict]:
        """
        Find top-K nearest hospitals using vectorized Haversine calculation with 
        a 2x capability weighting boost for matching persona affinities or disease categories.
        """
        if self.df is None or self.df.empty:
            return []

        # 1. Vectorized Haversine distance
        distances = self.calculate_distance(user_lat, user_lon, self.df["lat"], self.df["lon"])
        
        temp_df = self.df.copy()
        temp_df["distance"] = distances
        temp_df["rank_score"] = distances.copy()
        
        # 2. Specialty capability boost (2x rank score improvement = distance * 0.5)
        spec_col = "Primary_Specialties" if "Primary_Specialties" in temp_df.columns else "Specialties"
        affinity_col = "Persona_Affinity" if "Persona_Affinity" in temp_df.columns else None
        
        mask = pd.Series(False, index=temp_df.index)
        
        # Match by persona affinity (e.g. cardio, labs, derm, nutri, triage)
        if persona and affinity_col and affinity_col in temp_df.columns:
            mask = mask | temp_df[affinity_col].astype(str).str.contains(persona, case=False, na=False)
            
        # Match by disease category
        if disease_category and spec_col in temp_df.columns:
            mask = mask | temp_df[spec_col].astype(str).str.contains(disease_category, case=False, na=False)
            
        # Apply 2x boost to rank score
        temp_df.loc[mask, "rank_score"] = temp_df.loc[mask, "rank_score"] * 0.50
        
        # 3. Sort by rank score and select top K
        top_hospitals = temp_df.sort_values("rank_score").head(top_k)
        
        results = []
        name_col = "Hospital_Name" if "Hospital_Name" in top_hospitals.columns else "name"
        zone_col = "Zone" if "Zone" in top_hospitals.columns else "District"
        phone_col = "Ambulance_Emergency_Phone" if "Ambulance_Emergency_Phone" in top_hospitals.columns else "Contact_Number"
        icu_col = "ICU_Beds_Tier" if "ICU_Beds_Tier" in top_hospitals.columns else None
        
        for _, row in top_hospitals.iterrows():
            specialties_raw = row.get(spec_col, "General Multi-Specialty")
            specs = [s.strip() for s in str(specialties_raw).split(",") if s.strip()]
            
            results.append({
                "name": str(row[name_col]),
                "zone": str(row.get(zone_col, "Bangalore")),
                "city": str(row.get(zone_col, "Bangalore")),
                "specialties": specs,
                "distance": round(float(row["distance"]), 2),
                "phone": str(row.get(phone_col, "112 / 108")),
                "icu_tier": str(row.get(icu_col, "Tier 1 (>50 beds)")) if icu_col else "Tier 1",
                "emergency_24x7": bool(row.get("Emergency_24x7", True)),
                "address": str(row.get("Address", "Bangalore, Karnataka"))
            })
            
        return results
