# How to Run the Pregnancy App Project

## Prerequisites
- MongoDB should be installed and running
- Python installed (Anaconda/Miniconda)
- Node.js installed

---

## Step-by-Step Instructions

### Step 1: Start MongoDB
MongoDB should be running in the background. To check if it's running:
```powershell
Get-Process -Name mongod
```

If not running, start MongoDB service (usually it auto-starts on Windows).

---

### Step 2: Open 3 PowerShell/Terminal Windows

You need **3 separate terminals** running at the same time:
- Terminal 1: Node.js Backend Server
- Terminal 2: Flask ML Service
- Terminal 3: For testing/commands

---

### Step 3: Start the Node.js Backend Server

**In Terminal 1:**
```powershell
cd "c:\udemi_course\ML PBL\-Smart-Dynamic-Pricing-using-ML\pregnancy_app\server"
node src/index.js
```

✅ You should see: `Server is running on port 3000 and connected to MongoDB`

**Keep this terminal running!**

---

### Step 4: Start the Flask ML Service

**In Terminal 2:**
```powershell
cd "c:\udemi_course\ML PBL\-Smart-Dynamic-Pricing-using-ML\pregnancy_app\server\ml_service"
python app.py
```

✅ You should see: 
```
Starting ML Prediction Service on port 5000
Running on http://127.0.0.1:5000
```

**Keep this terminal running!**

---

### Step 5: Open the Application in Browser

Open your web browser and go to:

**Main Page:**
```
http://localhost:3000
```

**Patient Portal:**
```
http://localhost:3000/patient.html
```

**Doctor Portal:**
```
http://localhost:3000/doctor.html
```

---

## Quick Test Commands

To verify everything is working, open **Terminal 3** and run:

**Test Backend:**
```powershell
curl http://localhost:3000/api/health
```
Should return: `{"ok":true}`

**Test ML Service:**
```powershell
curl http://localhost:5000/health
```
Should return: `{"status":"ok","service":"ML Prediction Service"}`

---

## Summary - What's Running Where?

| Service | Port | URL |
|---------|------|-----|
| Node.js Backend | 3000 | http://localhost:3000 |
| Flask ML Service | 5000 | http://localhost:5000 |
| MongoDB | 27017 | mongodb://127.0.0.1:27017 |

---

## To Stop the Project

Press `Ctrl+C` in each terminal window to stop:
1. Stop Flask ML Service (Terminal 2)
2. Stop Node.js Backend (Terminal 1)
3. MongoDB can keep running in background

---

## Troubleshooting

### If you get "unable to fetch" errors:
1. Make sure both Node.js and Flask servers are running
2. Check the terminal outputs for error messages
3. Restart both servers (Ctrl+C then run the commands again)

### If port 3000 or 5000 is already in use:
```powershell
# Find what's using the port
netstat -ano | findstr :3000
netstat -ano | findstr :5000

# Kill the process (replace PID with the number from above)
Stop-Process -Id PID -Force
```

---

## For Your Minor Project Presentation

### Quick Start (All-in-One)
You can also create a batch file to start everything at once. Save this as `start_project.bat`:

```batch
@echo off
echo Starting Pregnancy Monitoring App...
echo.

start "MongoDB Check" cmd /k "echo Checking MongoDB... && timeout /t 2"
start "Node.js Backend" cmd /k "cd /d %~dp0server && echo Starting Backend Server... && node src/index.js"
timeout /t 3
start "Flask ML Service" cmd /k "cd /d %~dp0server\ml_service && echo Starting ML Service... && python app.py"
timeout /t 3
start http://localhost:3000

echo.
echo All services started!
echo Backend: http://localhost:3000
echo ML Service: http://localhost:5000
echo.
pause
```

Just double-click `start_project.bat` to start everything!

---

## Features to Demonstrate

1. **Patient Portal** - Register/Login, Fill Maternal Health Questionnaire
2. **Doctor Portal** - View patients, Perform Fetal Health Assessment
3. **ML Predictions** - Show risk assessments (Low/Mid/High risk)
4. **Dashboard** - Health monitoring features

---

Good luck with your minor project! 🚀
