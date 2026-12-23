"""Descriptive support counts for a valuation, independent of interval coverage."""


def comparable_support(data, car):
    same = data[(data["make"] == car["make"]) & (data["model"] == car["model"])]
    mileage_tolerance = max(30000, car["mileage"] * 0.25)
    similar = same[(same["year"].between(car["year"] - 1, car["year"] + 1)) &
                   ((same["engine"] - car["engine"]).abs() <= 10) &
                   ((same["mileage"] - car["mileage"]).abs() <= mileage_tolerance)]
    # Count distinct listing IDs where available.
    count = int(similar["addref"].nunique()) if "addref" in similar else len(similar)
    local = similar[similar["city"] == car["city"]]
    local_count = int(local["addref"].nunique()) if "addref" in local else len(local)
    level = "High" if count >= 30 else "Medium" if count >= 5 else "Low"
    return {"level": level, "comparable_count": count, "same_city_count": local_count,
            "method": "Same make and model, year within 1, engine within 10 cc, and mileage within 30,000 km or 25%, whichever is larger.",
            "note": "This describes historical data availability and is not a probability of accuracy."}
