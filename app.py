
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
import os
import sqlite3
import time
import math
from datetime import datetime, timezone

import requests
import numpy as np
from sklearn.linear_model import LinearRegression

app = Flask(__name__)
app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "change-this-secret-before-production"
)
app.config["TEMPLATES_AUTO_RELOAD"] = True

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "reviews.db")
PRICE_DB_PATH = os.path.join(BASE_DIR, "silver_history.db")

# Nebula Metals API
NEBULA_API_URL = "https://workspace.nebulaapi.com/silver_price"
API_TIMEOUT = 30
PRICE_CACHE_SECONDS = 600

SOCIAL = {
    "github": "https://github.com/Bhavy123321",
    "linkedin": "https://www.linkedin.com/in/bhavy-soni-6123a32b0/"
}

# Gujarat cities shown on the website
GUJARAT_CITIES = [
    "Ahmedabad",
    "Bhuj",
    "Gandhinagar",
    "Rajkot",
    "Surat",
    "Vadodara"
]

# Website city names to API-supported city names
API_CITY_NAMES = {
    "Ahmedabad": "Ahmedabad",
    "Bhuj": "Kutch",
    "Gandhinagar": "Gandhi Nagar",
    "Rajkot": "Rajkot",
    "Surat": "Surat",
    "Vadodara": "Vadodara"
}

# Silver purity
SILVER_PURITY = {
    "999": 0.999,
    "925": 0.925,
    "900": 0.900,
    "800": 0.800
}

# Prediction periods
HORIZON_LABELS = {
    "1h": "Next Hour",
    "1d": "Next Day",
    "1m": "Next Month (30 calendar days)"
}

HORIZON_SECONDS = {
    "1h": 3600,
    "1d": 86400,
    "1m": 30 * 86400
}

# API response cache
_price_cache = {}


@app.context_processor
def inject_globals():
    return {
        "cache_bust": int(time.time()),
        "SOCIAL": SOCIAL,
        "social": SOCIAL
    }


# ==========================================
# DATABASE SETUP
# ==========================================

def init_db():

    with sqlite3.connect(DB_PATH) as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS reviews (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                rating INTEGER NOT NULL,
                message TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

    with sqlite3.connect(PRICE_DB_PATH) as con:

        con.execute("""
            CREATE TABLE IF NOT EXISTS price_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                city TEXT NOT NULL,
                price_per_kg REAL NOT NULL,
                observed_at TEXT NOT NULL
            )
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS ix_price_city_time
            ON price_history(city, observed_at)
        """)


init_db()


# ==========================================
# REVIEWS
# ==========================================

def add_review(name, rating, message):

    with sqlite3.connect(DB_PATH) as con:

        con.execute(
            """
            INSERT INTO reviews
            (name, rating, message, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                name,
                rating,
                message,
                datetime.now().strftime("%Y-%m-%d %H:%M")
            )
        )


def get_reviews(limit=80):

    with sqlite3.connect(DB_PATH) as con:

        return con.execute(
            """
            SELECT name, rating, message, created_at
            FROM reviews
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,)
        ).fetchall()


# ==========================================
# FETCH LIVE SILVER PRICE
# ==========================================

def fetch_silver_price(city, force_refresh=False):

    if city not in GUJARAT_CITIES:
        raise ValueError("Please select a valid Gujarat city.")

    api_key = os.environ.get("NEBULA_API_KEY", "").strip()

    if not api_key:
        raise RuntimeError(
            "Nebula API key is missing. "
            "Set the NEBULA_API_KEY environment variable."
        )

    # Check cached API response
    now = time.time()
    cached = _price_cache.get(city)

    if (
        not force_refresh
        and cached
        and now - cached["cached_at"] < PRICE_CACHE_SECONDS
    ):
        return cached["data"]

    api_city = API_CITY_NAMES[city]

    try:

        response = requests.get(
            NEBULA_API_URL,
            params={"city": api_city},
            headers={
                "x-api-key": api_key,
                "Accept": "application/json"
            },
            timeout=API_TIMEOUT
        )

    except requests.exceptions.Timeout:

        raise RuntimeError(
            "Silver price provider timed out. Please try again later."
        )

    except requests.exceptions.RequestException:

        raise RuntimeError(
            "Unable to connect to the silver price provider. "
            "Check your internet connection."
        )

    if response.status_code == 401:
        raise RuntimeError(
            "Invalid Nebula API key. Please check your API key."
        )

    if response.status_code == 403:
        raise RuntimeError(
            "Nebula API access denied. Check your account permissions."
        )

    if response.status_code == 429:
        raise RuntimeError(
            "API request limit reached. Please try again later."
        )

    if response.status_code == 503:
        raise RuntimeError(
            "Silver price service is temporarily unavailable."
        )

    try:

        response.raise_for_status()
        data = response.json()

    except requests.exceptions.HTTPError:

        raise RuntimeError(
            f"API returned HTTP error {response.status_code}."
        )

    except ValueError:

        raise RuntimeError(
            "Invalid response received from the silver price API."
        )

    if not isinstance(data, dict) or not data.get("success"):

        message = data.get("message") if isinstance(data, dict) else None

        raise RuntimeError(
            message or "Unable to fetch silver price."
        )

    prices = data.get("prices") or {}
    silver = prices.get("silver") or {}

    if not isinstance(silver, dict):
        raise RuntimeError("Invalid silver price response.")

    try:

        price_per_kg = float(silver.get("pricePerKg") or 0)
        price_per_g = float(silver.get("pricePerGram") or 0)
        base_per_g = float(silver.get("basePricePerGram") or 0)
        gst_per_g = float(silver.get("gstAmountPerGram") or 0)

    except (TypeError, ValueError):

        raise RuntimeError(
            "Invalid silver price received from API."
        )

    # Reject invalid numerical values
    values = [
        price_per_kg,
        price_per_g,
        base_per_g,
        gst_per_g
    ]

    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("API returned an invalid numerical price.")

    if price_per_kg <= 0 and price_per_g > 0:
        price_per_kg = price_per_g * 1000

    if price_per_kg <= 0:
        raise RuntimeError(
            "API did not return a valid silver price."
        )

    metadata = data.get("metadata") or {}

    gst_included = bool(
        metadata.get("gst_included", True)
    )

    # Calculate GST split only when GST is included.
    if base_per_g <= 0 and gst_included:
        base_per_g = price_per_kg / 1000 / 1.03

    if gst_per_g <= 0 and gst_included and base_per_g > 0:
        gst_per_g = base_per_g * 0.03

    if not math.isfinite(base_per_g) or not math.isfinite(gst_per_g):
        raise RuntimeError("Invalid GST information received from API.")

    timestamp = (
        metadata.get("last_verified_against_market_iso")
        or data.get("timestamp")
        or data.get("date")
        or datetime.now(timezone.utc).isoformat()
    )

    engine_metadata = (
        (metadata.get("source_details") or {}).get("engine", {})
    )

    result = {
        "city": city,

        "price_per_kg_999": price_per_kg,

        "base_price_per_kg": base_per_g * 1000,

        "gst_per_kg": gst_per_g * 1000,

        "gst_included": gst_included,

        "timestamp": timestamp,

        "confidence": metadata.get(
            "confidence",
            "not provided"
        ),

        "sources": metadata.get(
            "sources_used",
            []
        ),

        "source": "Nebula Metals API",

        "rate_type": engine_metadata.get(
            "rate_type",
            "not provided"
        ),

        "stale": bool(
            engine_metadata.get("stale", False)
        ),

        "rate_note": (
            "Nebula currently returns one national silver benchmark "
            "for all cities. This is not a separate city-specific rate."
        )
    }

    # Save actual API price
    save_price_snapshot(city, price_per_kg)

    # Cache valid API result
    _price_cache[city] = {
        "data": result,
        "cached_at": now
    }

    return result


# ==========================================
# SAVE PRICE HISTORY
# ==========================================

def save_price_snapshot(city, price_per_kg):

    now = datetime.now(timezone.utc)
    now_text = now.isoformat()

    with sqlite3.connect(PRICE_DB_PATH) as con:

        last = con.execute(
            """
            SELECT observed_at
            FROM price_history
            WHERE city = ?
            ORDER BY observed_at DESC
            LIMIT 1
            """,
            (city,)
        ).fetchone()

        if last:

            try:

                previous = datetime.fromisoformat(last[0])

                if previous.tzinfo is None:
                    previous = previous.replace(
                        tzinfo=timezone.utc
                    )

                difference = (
                    now - previous
                ).total_seconds()

                if difference < PRICE_CACHE_SECONDS:
                    return

            except ValueError:
                pass

        con.execute(
            """
            INSERT INTO price_history
            (city, price_per_kg, observed_at)
            VALUES (?, ?, ?)
            """,
            (
                city,
                float(price_per_kg),
                now_text
            )
        )


# ==========================================
# GET CITY PRICE HISTORY
# ==========================================

def get_city_history(city, limit=5000):

    with sqlite3.connect(PRICE_DB_PATH) as con:

        # Fetch latest records first
        rows = con.execute(
            """
            SELECT price_per_kg, observed_at
            FROM price_history
            WHERE city = ?
            ORDER BY observed_at DESC
            LIMIT ?
            """,
            (city, limit)
        ).fetchall()

    # Reverse records so charts and models receive
    # observations in chronological order.
    return list(reversed(rows))


# ==========================================
# PRICE PREDICTION
# ==========================================

def forecast_from_history(city, horizon):

    if horizon not in HORIZON_SECONDS:
        raise ValueError("Invalid prediction period.")

    rows = get_city_history(city)

    if len(rows) < 8:

        raise RuntimeError(
            f"Only {len(rows)} real observations are available for {city}. "
            "At least 8 observations are required. "
            "Keep collecting live prices and try again later."
        )

    times = []
    prices = []

    for price, observed_at in rows:

        try:

            observed_time = datetime.fromisoformat(observed_at)

            if observed_time.tzinfo is None:
                observed_time = observed_time.replace(
                    tzinfo=timezone.utc
                )

            timestamp = observed_time.timestamp()
            price = float(price)

            if not math.isfinite(timestamp) or not math.isfinite(price):
                continue

            if price <= 0:
                continue

            times.append(timestamp)
            prices.append(price)

        except (TypeError, ValueError, OverflowError):
            continue

    if len(prices) < 8:

        raise RuntimeError(
            "Not enough valid historical observations are available."
        )

    prices_array = np.asarray(
        prices,
        dtype=float
    )

    times_array = np.asarray(
        times,
        dtype=float
    )

    # Use elapsed hours instead of large Unix timestamps.
    # This improves numerical stability.
    first_time = times_array[0]

    elapsed_hours = (
        (times_array - first_time) / 3600
    ).reshape(-1, 1)

    model = LinearRegression()

    model.fit(
        elapsed_hours,
        prices_array
    )

    target_time = (
        datetime.now(timezone.utc).timestamp()
        + HORIZON_SECONDS[horizon]
    )

    target_elapsed_hours = (
        target_time - first_time
    ) / 3600

    prediction = float(
        model.predict(
            np.asarray([[target_elapsed_hours]])
        )[0]
    )

    if not math.isfinite(prediction) or prediction <= 0:

        raise RuntimeError(
            "The prediction model returned an invalid result."
        )

    current = float(prices_array[-1])

    return {
        "predicted_price": prediction,

        "direction": (
            "UP"
            if prediction >= current
            else "DOWN"
        ),

        "change_pct": (
            (prediction / current - 1) * 100
        ),

        "observations": len(prices_array),

        "history_timestamp": rows[-1][1],

        "forecast_note": (
            "Experimental linear-trend estimate based on actual "
            "saved API observations. It is not a guaranteed market price."
        )
    }


# ==========================================
# TREND API
# ==========================================

@app.route("/api/trend")
def api_trend():

    city = request.args.get(
        "city",
        "Ahmedabad"
    )

    if city not in GUJARAT_CITIES:

        return jsonify({
            "ok": False,
            "error": "Please choose a Gujarat city."
        }), 400

    # Now returns the latest 30 observations
    rows = get_city_history(city, 30)

    if not rows:

        return jsonify({
            "ok": False,
            "error": (
                "Trend will appear after actual live "
                "price observations have been collected."
            )
        }), 503

    return jsonify({
        "ok": True,

        "labels": [
            datetime.fromisoformat(row[1])
            .astimezone()
            .strftime("%d %b %H:%M")
            for row in rows
        ],

        "values": [
            round(float(row[0]), 2)
            for row in rows
        ],

        "source": "Saved Nebula Metals API observations",

        "note": (
            "Only actual fetched prices are plotted. "
            "No synthetic values are added."
        )
    })


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def index():

    result = None

    selected_horizon = request.form.get(
        "horizon",
        "1h"
    )

    selected_city = request.form.get(
        "city",
        "Ahmedabad"
    )

    selected_purity = request.form.get(
        "purity",
        "999"
    )

    if request.method == "POST":

        city = (
            request.form.get("city") or ""
        ).strip()

        horizon = (
            request.form.get("horizon") or ""
        ).strip()

        purity = (
            request.form.get("purity") or ""
        ).strip()

        if (
            city not in GUJARAT_CITIES
            or horizon not in HORIZON_LABELS
            or purity not in SILVER_PURITY
        ):

            flash(
                "Please select a valid Gujarat city, "
                "prediction period and silver purity.",
                "error"
            )

            return redirect(url_for("index"))

        selected_city = city
        selected_horizon = horizon
        selected_purity = purity

        try:

            market = fetch_silver_price(city)

            factor = SILVER_PURITY[purity]

            # Apply selected purity to the API's base price
            # and actual GST amount. Do not add GST twice.
            if (
                market["gst_included"]
                and market["base_price_per_kg"] > 0
            ):

                base_purity_kg = (
                    market["base_price_per_kg"] * factor
                )

                gst_purity_kg = (
                    market["gst_per_kg"] * factor
                )

                current_kg = (
                    base_purity_kg + gst_purity_kg
                )

            else:

                current_kg = (
                    market["price_per_kg_999"] * factor
                )

            current_g = current_kg / 1000

            # Calculate forecast from actual saved observations
            forecast = forecast_from_history(
                city,
                horizon
            )

            predicted_kg = (
                forecast["predicted_price"] * factor
            )

            predicted_g = predicted_kg / 1000

            result = {
                "city": city,

                "state": "Gujarat",

                "horizon": HORIZON_LABELS[horizon],

                "purity": purity,

                "market_source": "live",

                "market_timestamp": market["timestamp"],

                "current_per_g": current_g,

                "current_per_kg": current_kg,

                "predicted_per_g": predicted_g,

                "predicted_per_kg": predicted_kg,

                "prices": {
                    "p1": predicted_g,
                    "p10": predicted_g * 10,
                    "p100": predicted_g * 100
                },

                "direction": forecast["direction"],

                "move_pct": forecast["change_pct"],

                "observations": forecast["observations"],

                "source": market["source"],

                "confidence": market["confidence"],

                "rate_type": market["rate_type"],

                "stale": market["stale"],

                "gst_included": market["gst_included"],

                "rate_note": market["rate_note"],

                "forecast_note": forecast["forecast_note"]
            }

        except Exception as exc:

            app.logger.exception(
                "Silver price request failed"
            )

            flash(str(exc), "error")

    return render_template(
        "index.html",

        states=["Gujarat"],

        cities=GUJARAT_CITIES,

        result=result,

        social=SOCIAL,

        selected_horizon=selected_horizon,

        selected_city=selected_city,

        selected_purity=selected_purity
    )


# ==========================================
# ABOUT PAGE
# ==========================================

@app.route("/about")
def about():

    return render_template(
        "about.html",
        title="About",
        social=SOCIAL
    )


# ==========================================
# REVIEWS PAGE
# ==========================================

@app.route("/reviews", methods=["GET", "POST"])
def reviews():

    if request.method == "POST":

        name = (
            request.form.get("name") or ""
        ).strip()

        message = (
            request.form.get("message") or ""
        ).strip()

        try:

            rating = int(
                request.form.get("rating") or 5
            )

        except ValueError:

            rating = 0

        if not name or not message:

            flash(
                "Please enter your name and message.",
                "error"
            )

            return redirect(url_for("reviews"))

        if rating < 1 or rating > 5:

            flash(
                "Rating must be between 1 and 5.",
                "error"
            )

            return redirect(url_for("reviews"))

        add_review(
            name,
            rating,
            message
        )

        flash(
            "Review submitted successfully!",
            "success"
        )

        return redirect(url_for("reviews"))

    return render_template(
        "reviews.html",
        reviews=get_reviews(),
        social=SOCIAL
    )


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.environ.get("PORT", 5000)),
        debug=False
    )
