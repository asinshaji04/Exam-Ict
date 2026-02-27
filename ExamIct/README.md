# Eurovision Points Prediction Flask Application

This Flask application uses a trained machine learning model to predict Eurovision Points based on song characteristics.

## Project Structure

```
ExamIct/
├── dataset.xlsx                 # Original Eurovision dataset
├── exam.py                      # Original exploratory analysis script
├── train_model.py              # Task 7: Model training and saving script
├── app.py                       # Task 9: Flask application with prediction logic
├── requirements.txt             # Python dependencies
├── templates/
│   └── index.html              # Task 8: HTML form for user input
└── trained_model.pkl           # Saved trained model (generated after running train_model.py)
```

## Tasks Completed

### Task 7: Save Your Trained Model
- **File**: `train_model.py`
- **Description**: Loads the Eurovision dataset, preprocesses it, trains a GradientBoostingRegressor model, and saves it using joblib
- **Output Files**:
  - `trained_model.pkl`: The trained model
  - `feature_columns.pkl`: Feature names needed for preprocessing

### Task 8: Modify index.html - User Input Form
- **File**: `templates/index.html`
- **Features**:
  - **Song.In.English**: Dropdown (Yes/No)
  - **Group.Solo**: Dropdown (Group/Solo)
  - **Danceability**: Number input (0.0 - 1.0)
  - **Energy**: Number input (0.0 - 1.0)
- **UI/UX**:
  - Modern gradient background
  - Responsive design
  - Loading indicator during prediction
  - Error message display
  - Real-time result display

### Task 9: Backend Prediction Logic
- **File**: `app.py`
- **Functionality**:
  - Loads the trained model and feature columns
  - Implements `/predict` endpoint that accepts JSON data
  - Preprocesses user input (one-hot encodes categorical variables)
  - Returns predicted Eurovision Points
  - Includes error handling and validation
  - Health check endpoint at `/health`

## Installation & Setup

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train and Save the Model
Run the training script to generate the trained model files:
```bash
python train_model.py
```

This will create:
- `trained_model.pkl` - The trained GradientBoostingRegressor model
- `feature_columns.pkl` - The list of feature column names

### 3. Run the Flask Application
```bash
python app.py
```

The application will start at `http://localhost:5000`

## Usage

1. Open your web browser and navigate to `http://localhost:5000`
2. Fill in the form with your song's characteristics:
   - Select "Yes" or "No" for "Song in English"
   - Select "Group" or "Solo"
   - Enter Danceability value (0.0 - 1.0)
   - Enter Energy value (0.0 - 1.0)
3. Click "Predict Eurovision Points"
4. The predicted points will be displayed below the form

## API Endpoints

### GET /
Returns the main prediction form

### POST /predict
Accepts JSON data with the following structure:
```json
{
  "song_in_english": "1",
  "group_solo": "Solo",
  "danceability": 0.75,
  "energy": 0.85,
  "artist_gender": "Unknown"
}
```

**Response** (Success):
```json
{
  "success": true,
  "prediction": 245.67,
  "message": "Predicted Eurovision Points: 245.67"
}
```

**Response** (Error):
```json
{
  "error": "Error message description"
}
```

### GET /health
Health check endpoint that returns:
```json
{
  "status": "OK",
  "model_loaded": true
}
```

## Model Information

- **Algorithm**: GradientBoostingRegressor
- **Target Variable**: Points (Eurovision voting points)
- **Features**: 18 musical and categorical features
- **Training/Testing Split**: 80/20
- **Evaluation Metric**: Mean Absolute Error (MAE)

## Key Features Used for Prediction

### Categorical Features (One-Hot Encoded):
- Artist.gender (Male/Female/Unknown)
- Group.Solo (Group/Solo)
- Song.In.English (Yes/No)

### Numerical Features:
- energy: Energy level of the song (0-1)
- danceability: How suitable for dancing (0-1)
- acousticness, speechiness, liveness, valence
- tempo, loudness, key, mode, time_signature
- duration, Year, Happiness, Song.Quality

## Default Values

For features not provided through the form, the following defaults are used:
- Year: 2024
- acousticness: 0.5
- speechiness: 0.3
- liveness: 0.2
- valence: 0.5
- tempo: 120 BPM
- loudness: -5 dB
- key: 0
- mode: 1
- time_signature: 4
- duration: 180 seconds
- Happiness: 0.5
- Song.Quality: 0.5
- Artist.gender: Unknown

## Troubleshooting

### "Model file not found" Error
- Ensure you've run `python train_model.py` first to generate the model files
- Check that `trained_model.pkl` and `feature_columns.pkl` exist in the project directory

### Form not submitting
- Check browser console for JavaScript errors
- Ensure all required fields are filled
- Try accessing the health endpoint: `http://localhost:5000/health`

### Network errors
- Verify Flask app is running
- Check that you're accessing the correct URL
- Try clearing browser cache and cookies

## Files Generated During Execution

After running `train_model.py`:
- `trained_model.pkl` (2-5 MB): The serialized trained model
- `feature_columns.pkl` (few KB): List of feature column names

These files are required for the Flask app to function properly.

## Notes

- The model expects specific features in a specific order; the app handles preprocessing automatically
- All predictions are based on the training data distribution
- For best results, input values should be within reasonable ranges (0-1 for normalized features)
- The prediction is a point estimate from the regression model
