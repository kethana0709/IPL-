def load_sample():
    """
    Loads a server-side sample image directly and runs water-body weed analysis.
    """
    try:
        data = request.get_json(force=True)
        rel_path = data.get("path")
        digestion_days = float(data.get("digestion_days", 35.0))
        biomass_kg = float(data.get("biomass_kg", 1000.0))
        baseline_coverage_pct = float(data.get("baseline_coverage_pct", 12.0))
        if digestion_days <= 0 or biomass_kg <= 0:
            return jsonify({"error": "Validation Error: Digestion Duration and Harvested Biomass must be strictly positive."}), 400
        full_p = BASE_DIR / rel_path
        if not full_p.exists():
            return jsonify({"error": "Sample file not found."}), 404
        with Image.open(str(full_p)) as img:
            cv_result = analyze_weed_image(img)
        weed_pct = cv_result["weed_coverage_pct"]
        biogas_result = compute_biogas_recommendations(
            weed_coverage_pct=weed_pct,
            baseline_coverage_pct=baseline_coverage_pct,
            digestion_days=digestion_days,
            biomass_kg=biomass_kg
        )
        return jsonify({
            "success": True,
            "filename": full_p.name,
            **cv_result,
            **biogas_result
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Starting BioSight Web App on http://127.0.0.1:{port}")
    app.run(host="127.0.0.1", port=port, debug=False)

    
    
  
