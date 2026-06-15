import unittest
import json
from app import app

class TestPlacementPredictor(unittest.TestCase):
    def setUp(self):
        # Configure app for testing
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_home_route(self):
        """Test that the homepage load returns status code 200 and renders HTML content."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'<!DOCTYPE html>', response.data)
        self.assertIn(b'Placement.AI', response.data)

    def test_metadata_route(self):
        """Test that the metadata route returns valid model metrics and comparative data."""
        response = self.client.get('/metadata')
        self.assertEqual(response.status_code, 200)
        
        data = json.loads(response.data.decode('utf-8'))
        self.assertIn("rf_metrics", data)
        self.assertIn("model_accuracies", data)
        self.assertIn("confusion_matrix", data)
        self.assertIn("feature_importance", data)
        self.assertIn("roc_points", data)
        
        # Verify model evaluation benchmarks
        self.assertIn("Random Forest (Optimized)", data["model_accuracies"])
        self.assertIn("Logistic Regression", data["model_accuracies"])

    def test_predict_likely_placed(self):
        """Test prediction for a student profile with strong metrics (should result in Placed)."""
        payload = {
            "CGPA": 9.2,
            "Prev_Sem_Result": 9.0,
            "Academic_Performance": 9,
            "Projects_Completed": 5,
            "Internship_Experience": "Yes",
            "IQ": 125,
            "Communication_Skills": 9,
            "Extra_Curricular_Score": 8
        }
        
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data.decode('utf-8'))
        
        self.assertEqual(data["prediction"], "Likely to be Placed")
        self.assertGreaterEqual(data["probability"], 50.0)
        self.assertIn("feature_importance", data)
        self.assertIn("suggestions", data)
        self.assertEqual(data["student_stats"]["Internship_Experience"], "Yes")

    def test_predict_unlikely_placed(self):
        """Test prediction for a student profile with weak metrics (should result in Not Placed)."""
        payload = {
            "CGPA": 5.2,
            "Prev_Sem_Result": 5.0,
            "Academic_Performance": 2,
            "Projects_Completed": 0,
            "Internship_Experience": "No",
            "IQ": 85,
            "Communication_Skills": 3,
            "Extra_Curricular_Score": 2
        }
        
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data.decode('utf-8'))
        
        self.assertEqual(data["prediction"], "Placement Unlikely")
        self.assertLess(data["probability"], 50.0)
        self.assertIn("suggestions", data)
        # Verify we get constructive feedback
        self.assertGreater(len(data["suggestions"]), 0)
        
    def test_predict_missing_fields(self):
        """Test prediction with partial fields to check robustness against missing inputs."""
        payload = {
            "CGPA": 8.0,
            "Projects_Completed": 3
            # IQ, communication, and others are omitted
        }
        
        response = self.client.post(
            '/predict',
            data=json.dumps(payload),
            content_type='application/json'
        )
        
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data.decode('utf-8'))
        self.assertIn("prediction", data)
        self.assertIn("probability", data)

if __name__ == '__main__':
    unittest.main()
