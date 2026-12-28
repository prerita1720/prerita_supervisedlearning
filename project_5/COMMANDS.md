# Step-by-step commands

## 1. Run on your computer (Python 3.11 or newer)
Unzip, open a terminal inside the `Smart-Outcome-Predictor` folder:

    python -m venv venv
    venv\Scripts\activate            (Windows CMD)
    source venv/bin/activate         (macOS/Linux)
    pip install -r requirements-dev.txt
    jupyter notebook

Open the notebook and choose "Restart & Run All". Then:

    streamlit run app.py

## 2. Upload to GitHub
Create an empty PUBLIC repository named Smart-Outcome-Predictor, then:

    git init
    git add .
    git commit -m "Smart Outcome Predictor"
    git branch -M main
    git remote add origin https://github.com/YOUR_USERNAME/Smart-Outcome-Predictor.git
    git push -u origin main

## 3. Deploy
On share.streamlit.io: Create app, pick the repository, branch `main`, file `app.py`.
In Advanced settings choose Python 3.12, then Deploy.

## 4. Finish
- Put the app URL and video link in README.md, then: git commit -am "Add links" && git push
- Add screenshots of your running app to images/ and commit them (git add images).
- Record the 5-10 minute video with webcam and notebook (OBS Studio).
