# SWYNEX-Model-or-API-Integration

## AI Student Performance Classification — Terminal Prototype

This project integrates a Scikit-learn model into an interactive Python terminal application with a professional dashboard-style display.

### Inputs
- Daily study hours
- Attendance percentage
- Previous exam marks

### Output
A demonstration category: `Good` or `Needs Improvement`.

### Technologies
Python, Pandas, Scikit-learn, and Rich.

### Run the project
1. Install Python 3.10 or later.
2. Open a terminal in this folder.
3. Install libraries: `pip install -r requirements.txt`
4. Start the program: `python main.py`

### Example test values
- Study hours: `5`
- Attendance: `85`
- Previous marks: `75`

The program prints the actual prediction and evaluation metrics when run. Do not claim a result until you have executed the code.

### Files
- `main.py` — interactive terminal interface
- `model.py` — model training, evaluation, and prediction
- `dataset.csv` — synthetic demonstration dataset
- `PROJECT-DOCUMENTATION.md` — task documentation
- `SAMPLE-OUTPUT.md` — test instructions

### Limitations and responsible use
The dataset is synthetic, small, and uses illustrative labels. It contains no real student records. Model probability is not a guarantee of correctness. Do not use this prototype for grading, admissions, scholarships, or other consequential decisions. Real use would require consent-based representative data, privacy protection, fairness testing, and expert validation.

After running the program, save your own terminal screenshot in `screenshots/` and upload it to this repository.
