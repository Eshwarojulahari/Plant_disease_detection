def get_treatment(disease_name):

    treatments = {
        "Leaf Spot Disease": {
            "pesticide": "Mancozeb / Chlorothalonil",
            "precaution": "Remove infected leaves and avoid overhead watering"
        },
        "Early Blight": {
            "pesticide": "Copper-based fungicide",
            "precaution": "Ensure proper air circulation and crop rotation"
        },
        "Healthy": {
            "pesticide": "None",
            "precaution": "Maintain regular irrigation and monitoring"
        }
    }

    # Default case (important)
    return treatments.get(
        disease_name,
        {
            "pesticide": "Consult agricultural expert",
            "precaution": "Monitor plant regularly"
        }
    )
