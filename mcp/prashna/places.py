"""Offline gazetteer: place name -> (latitude, longitude). Copied from mcp/panchang/places.py.

The Prashna MCP never calls the internet. A caller can pass only a `place_name` such as "Mumbai" or
"Edison, NJ" and the coordinates come from this table (the time zone defaults to Asia/Kolkata for places inside India). For any other place the caller supplies latitude and longitude.

Accuracy: coordinates are city-centre values, good to about 0.01 degree. Sunrise moves about 4 seconds per
0.01 degree of longitude, so for a precise local Panchang pass the exact coordinates.
"""

from __future__ import annotations

import re
from typing import Optional

# name -> (lat, lon)
_CITIES: dict[str, tuple[float, float]] = {
    # --- India: metros and state capitals ---
    "mumbai": (19.0760, 72.8777), "new delhi": (28.6139, 77.2090), "delhi": (28.6139, 77.2090),
    "kolkata": (22.5726, 88.3639), "chennai": (13.0827, 80.2707), "bengaluru": (12.9716, 77.5946),
    "hyderabad": (17.3850, 78.4867), "ahmedabad": (23.0225, 72.5714), "pune": (18.5204, 73.8567),
    "jaipur": (26.9124, 75.7873), "lucknow": (26.8467, 80.9462), "kanpur": (26.4499, 80.3319),
    "nagpur": (21.1458, 79.0882), "indore": (22.7196, 75.8577), "bhopal": (23.2599, 77.4126),
    "patna": (25.5941, 85.1376), "vadodara": (22.3072, 73.1812), "surat": (21.1702, 72.8311),
    "thane": (19.2183, 72.9781), "navi mumbai": (19.0330, 73.0297), "gurugram": (28.4595, 77.0266),
    "noida": (28.5355, 77.3910), "ghaziabad": (28.6692, 77.4538), "faridabad": (28.4089, 77.3178),
    "chandigarh": (30.7333, 76.7794), "dehradun": (30.3165, 78.0322), "shimla": (31.1048, 77.1734),
    "srinagar": (34.0837, 74.7973), "jammu": (32.7266, 74.8570), "leh": (34.1526, 77.5771),
    "ranchi": (23.3441, 85.3096), "raipur": (21.2514, 81.6296), "bhubaneswar": (20.2961, 85.8245),
    "guwahati": (26.1445, 91.7362), "gangtok": (27.3389, 88.6065), "imphal": (24.8170, 93.9368),
    "agartala": (23.8315, 91.2868), "shillong": (25.5788, 91.8933), "panaji": (15.4909, 73.8278),
    "thiruvananthapuram": (8.5241, 76.9366), "kochi": (9.9312, 76.2673), "kozhikode": (11.2588, 75.7804),
    "coimbatore": (11.0168, 76.9558), "madurai": (9.9252, 78.1198), "tiruchirappalli": (10.7905, 78.7047),
    "thanjavur": (10.7870, 79.1378), "salem": (11.6643, 78.1460), "erode": (11.3410, 77.7172),
    "mysuru": (12.2958, 76.6394), "mangaluru": (12.9141, 74.8560), "udupi": (13.3409, 74.7421),
    "hubballi": (15.3647, 75.1240), "belagavi": (15.8497, 74.4977), "visakhapatnam": (17.6868, 83.2185),
    "vijayawada": (16.5062, 80.6480), "guntur": (16.3067, 80.4365), "tirupati": (13.6288, 79.4192),
    "warangal": (17.9689, 79.5941), "kolhapur": (16.7050, 74.2433), "nashik": (19.9975, 73.7898),
    "aurangabad": (19.8762, 75.3433), "solapur": (17.6599, 75.9064), "nanded": (19.1383, 77.3210),
    "rajkot": (22.3039, 70.8022), "jamnagar": (22.4707, 70.0577), "bhavnagar": (21.7645, 72.1519),
    "gandhinagar": (23.2156, 72.6369), "jodhpur": (26.2389, 73.0243), "udaipur": (24.5854, 73.7125),
    "kota": (25.2138, 75.8648), "ajmer": (26.4499, 74.6399), "bikaner": (28.0229, 73.3119),
    "amritsar": (31.6340, 74.8723), "ludhiana": (30.9010, 75.8573), "jalandhar": (31.3260, 75.5762),
    "agra": (27.1767, 78.0081), "meerut": (28.9845, 77.7064), "allahabad": (25.4358, 81.8463),
    "prayagraj": (25.4358, 81.8463), "varanasi": (25.3176, 82.9739), "gorakhpur": (26.7606, 83.3732),
    "bareilly": (28.3670, 79.4304), "gwalior": (26.2183, 78.1828), "jabalpur": (23.1815, 79.9864),
    "ujjain": (23.1765, 75.7885), "gaya": (24.7955, 85.0002), "cuttack": (20.4625, 85.8830),
    "jamshedpur": (22.8046, 86.2029), "dhanbad": (23.7957, 86.4304), "siliguri": (26.7271, 88.3953),
    "bhilai": (21.2090, 81.4285), "loni": (28.7516, 77.2884), "meerut city": (28.9845, 77.7064),
    "puducherry": (11.9416, 79.8083), "port blair": (11.6234, 92.7265),
    # --- India: pilgrimage places ---
    "ayodhya": (26.7922, 82.1998), "mathura": (27.4924, 77.6737), "vrindavan": (27.5800, 77.7000),
    "haridwar": (29.9457, 78.1642), "rishikesh": (30.0869, 78.2676), "kedarnath": (30.7352, 79.0669),
    "badrinath": (30.7433, 79.4938), "dwarka": (22.2394, 68.9678), "somnath": (20.8880, 70.4013),
    "puri": (19.8135, 85.8312), "rameswaram": (9.2876, 79.3129), "kanyakumari": (8.0883, 77.5385),
    "shirdi": (19.7645, 74.4769), "pushkar": (26.4897, 74.5511), "kurukshetra": (29.9695, 76.8783),
    "nathdwara": (24.9373, 73.8222), "tirumala": (13.6833, 79.3474), "pandharpur": (17.6792, 75.3320),
    "trimbakeshwar": (19.9322, 73.5310), "ujjain mahakal": (23.1828, 75.7683), "gokarna": (14.5479, 74.3188),
    "kanchipuram": (12.8342, 79.7036), "srirangam": (10.8625, 78.6900), "chidambaram": (11.3993, 79.6937),
    "bodh gaya": (24.6961, 84.9869), "amarnath": (34.2148, 75.5003), "vaishno devi": (33.0305, 74.9490),
    # --- South Asia ---
    "kathmandu": (27.7172, 85.3240), "pokhara": (28.2096, 83.9856), "colombo": (6.9271, 79.8612),
    "dhaka": (23.8103, 90.4125), "karachi": (24.8607, 67.0011), "lahore": (31.5204, 74.3587),
    "islamabad": (33.6844, 73.0479), "thimphu": (27.4728, 89.6393), "kabul": (34.5553, 69.2075),
    "male": (4.1755, 73.5093),
    # --- Asia / Middle East ---
    "singapore": (1.3521, 103.8198), "kuala lumpur": (3.1390, 101.6869), "bangkok": (13.7563, 100.5018),
    "jakarta": (-6.2088, 106.8456), "denpasar": (-8.6705, 115.2126), "hong kong": (22.3193, 114.1694),
    "tokyo": (35.6762, 139.6503), "dubai": (25.2048, 55.2708), "abu dhabi": (24.4539, 54.3773),
    "doha": (25.2854, 51.5310), "muscat": (23.5880, 58.3829), "kuwait city": (29.3759, 47.9774),
    "manama": (26.2285, 50.5860), "riyadh": (24.7136, 46.6753), "jeddah": (21.4858, 39.1925),
    "tel aviv": (32.0853, 34.7818), "istanbul": (41.0082, 28.9784),
    # --- Europe ---
    "london": (51.5074, -0.1278), "leicester": (52.6369, -1.1398), "birmingham": (52.4862, -1.8904),
    "manchester": (53.4808, -2.2426), "paris": (48.8566, 2.3522), "berlin": (52.5200, 13.4050),
    "amsterdam": (52.3676, 4.9041), "zurich": (47.3769, 8.5417), "geneva": (46.2044, 6.1432),
    "dublin": (53.3498, -6.2603), "rome": (41.9028, 12.4964), "madrid": (40.4168, -3.7038),
    "stockholm": (59.3293, 18.0686), "moscow": (55.7558, 37.6173),
    # --- Americas ---
    "new york": (40.7128, -74.0060), "edison": (40.5187, -74.4121), "chicago": (41.8781, -87.6298),
    "houston": (29.7604, -95.3698), "dallas": (32.7767, -96.7970), "atlanta": (33.7490, -84.3880),
    "san francisco": (37.7749, -122.4194), "san jose": (37.3382, -121.8863), "los angeles": (34.0522, -118.2437),
    "seattle": (47.6062, -122.3321), "washington": (38.9072, -77.0369), "boston": (42.3601, -71.0589),
    "miami": (25.7617, -80.1918), "denver": (39.7392, -104.9903), "phoenix": (33.4484, -112.0740),
    "toronto": (43.6532, -79.3832), "vancouver": (49.2827, -123.1207), "mississauga": (43.5890, -79.6441),
    "calgary": (51.0447, -114.0719), "montreal": (45.5017, -73.5673), "mexico city": (19.4326, -99.1332),
    "sao paulo": (-23.5505, -46.6333), "port of spain": (10.6549, -61.5019), "georgetown": (6.8013, -58.1551),
    "paramaribo": (5.8520, -55.2038),
    # --- Oceania / Africa ---
    "sydney": (-33.8688, 151.2093), "melbourne": (-37.8136, 144.9631), "perth": (-31.9505, 115.8605),
    "brisbane": (-27.4698, 153.0251), "auckland": (-36.8485, 174.7633), "wellington": (-41.2866, 174.7756),
    "suva": (-18.1416, 178.4419), "nairobi": (-1.2921, 36.8219), "johannesburg": (-26.2041, 28.0473),
    "durban": (-29.8587, 31.0218), "cape town": (-33.9249, 18.4241), "port louis": (-20.1609, 57.5012),
    "kampala": (0.3476, 32.5825), "dar es salaam": (-6.7924, 39.2083), "lagos": (6.5244, 3.3792),
    "cairo": (30.0444, 31.2357),
}

_ALIASES: dict[str, str] = {
    "bombay": "mumbai", "calcutta": "kolkata", "madras": "chennai", "bangalore": "bengaluru",
    "poona": "pune", "benares": "varanasi", "banaras": "varanasi", "kashi": "varanasi",
    "trivandrum": "thiruvananthapuram", "cochin": "kochi", "calicut": "kozhikode", "mysore": "mysuru",
    "baroda": "vadodara", "vizag": "visakhapatnam", "gurgaon": "gurugram", "mangalore": "mangaluru",
    "hubli": "hubballi", "belgaum": "belagavi", "trichy": "tiruchirappalli", "tanjore": "thanjavur",
    "panjim": "panaji", "goa": "panaji", "pondicherry": "puducherry", "ujjain": "ujjain",
    "nasik": "nashik", "tirupathi": "tirupati", "jagannath puri": "puri", "gaya ji": "gaya",
    "ayodhya dham": "ayodhya", "brindavan": "vrindavan", "hardwar": "haridwar", "dwaraka": "dwarka",
    "new york city": "new york", "nyc": "new york", "washington dc": "washington", "washington, dc": "washington",
    "sf": "san francisco", "la": "los angeles", "kl": "kuala lumpur", "hk": "hong kong",
    "banglore": "bengaluru", "bengalooru": "bengaluru", "allahabad (prayagraj)": "prayagraj",
    "sri lanka": "colombo", "nepal": "kathmandu", "uk": "london", "mauritius": "port louis",
}

_COUNTRY_WORDS = {
    "in", "india", "usa", "us", "uk", "uae", "nj", "ny", "ca", "tx", "il", "ga", "wa", "ma", "fl", "va",
    "maharashtra", "gujarat", "karnataka", "tamil nadu", "kerala", "telangana", "rajasthan",
    "uttar pradesh", "madhya pradesh", "west bengal", "bihar", "odisha", "punjab", "haryana", "assam",
    "andhra pradesh", "uttarakhand", "jharkhand", "chhattisgarh", "canada", "australia", "england",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ,.()'-]", " ", text.lower())).strip()


def lookup_place(name: str) -> Optional[tuple[str, float, float]]:
    """Find a place by name. Accepts 'Mumbai', 'Mumbai, India', 'Edison, NJ, USA', 'Bombay' ...

    Returns (canonical name, latitude, longitude) or None.
    """
    text = _norm(name)
    if not text:
        return None
    candidates = [text]
    parts = [p.strip() for p in text.split(",") if p.strip()]
    candidates += parts
    # progressively drop trailing words such as state or country names
    words = text.replace(",", " ").split()
    for n in range(len(words) - 1, 0, -1):
        candidates.append(" ".join(words[:n]))
    for cand in candidates:
        cand = cand.strip(" .")
        if not cand or cand in _COUNTRY_WORDS:
            continue
        cand = _ALIASES.get(cand, cand)
        if cand in _CITIES:
            lat, lon = _CITIES[cand]
            return cand.title(), lat, lon
    return None


def known_places() -> list[str]:
    return sorted(c.title() for c in _CITIES)
