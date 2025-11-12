# Smart Attendance Management System

A web-based smart attendance management platform that uses face recognition technology to automate the process of marking students present or absent. This system eliminates manual roll calls and provides real-time attendance tracking with high accuracy.

## 🚀 Features

### Core Functionality
- **Automated Attendance**: Eliminate manual attendance marking through face recognition
- **Multi-Face Recognition**: Detect and recognize multiple students simultaneously
- **Real-time Processing**: Live camera feed with instant recognition results
- **Local-First Architecture**: Works completely offline with no cloud dependencies
- **Responsive Design**: Adapts to any screen size and device

### User Interface
- Clean and intuitive dashboard
- Live camera feed with start/stop controls
- Real-time counters for total, present, and absent students
- Visual status indicators (green for present, red for absent)
- Student registration with multi-photo capture
- Attendance report export functionality

### Technical Features
- **Face Learning System**: Captures multiple photos during registration for robust recognition
- **SQLite Database**: Local storage for student data and attendance records
- **CSV Export**: Generate attendance reports for school records
- **Error Handling**: Comprehensive error handling for camera access and recognition failures
- **Session Management**: Track attendance by session with unique session IDs

## 📋 Requirements

### System Requirements
- Windows 10/11 (or Linux/macOS with minor modifications)
- Python 3.8 or higher
- Webcam or USB camera
- Minimum 4GB RAM (8GB recommended)
- 2GB free disk space

### Python Dependencies
- Flask 2.3.3
- OpenCV 4.8.1.78
- face-recognition 1.3.0
- NumPy 1.24.3
- dlib 19.24.2
- CMake 3.27.7
- Pillow 10.0.1

## 🛠️ Installation

### Step 1: Clone or Download
Download this project to your local machine.

### Step 2: Install Python Dependencies
```bash
# Navigate to project directory
cd Insight

# Install required packages
pip install -r requirements.txt
```

**Note**: Installing `dlib` and `face-recognition` may take some time as they require compilation. If you encounter issues:

#### For Windows:
1. Install Visual Studio Build Tools
2. Install CMake
3. Try: `pip install cmake dlib face-recognition`

#### For Linux:
```bash
sudo apt-get update
sudo apt-get install build-essential cmake
sudo apt-get install libopenblas-dev liblapack-dev
sudo apt-get install libx11-dev libgtk-3-dev
pip install -r requirements.txt
```

### Step 3: Run the Application
```bash
python app_enhanced.py
```

The application will start on `http://localhost:5000`

**Default Login Credentials:**
- Username: `admin`
- Password: `admin123`

## 🗺️ Application Routes

### Public Routes (No Authentication Required)
| Route | Method | Description | Template |
|-------|--------|-------------|----------|
| `/` | GET | Landing page with system overview | `landing.html` |
| `/login` | GET/POST | User login page and authentication | `login.html` |
| `/signup` | GET/POST | User registration page | `signup.html` |

### Protected Routes (Authentication Required)
| Route | Method | Description | Template |
|-------|--------|-------------|----------|
| `/dashboard` | GET | Main dashboard with system overview | `dashboard.html` |
| `/dashboard/attendance` | GET | Attendance session management | `index.html` |
| `/register` | GET/POST | Student registration with face capture | `register.html` |
| `/classes` | GET/POST | Class management interface | `classes.html` |
| `/students` | GET/POST/DELETE | Student management interface | `students.html` |
| `/analytics` | GET | Attendance analytics and reports | `analytics.html` |
| `/teacher` | GET | Teacher dashboard and tools | `teacher.html` |
| `/chatbot` | GET/POST | AI assistant for system help | `chatbot.html` |
| `/logout` | GET | User logout and session termination | Redirects to `/` |

### API Routes
| Route | Method | Description | Response |
|-------|--------|-------------|----------|
| `/api/recognize` | POST | Face recognition for attendance | JSON |
| `/api/register_student` | POST | Register new student with face data | JSON |
| `/api/get_students` | GET | Retrieve all registered students | JSON |
| `/api/delete_student/<id>` | DELETE | Remove student from system | JSON |
| `/api/export_attendance` | GET | Export attendance data as CSV | File Download |
| `/api/get_attendance_data` | GET | Get attendance statistics | JSON |
| `/api/chat` | POST | Chatbot conversation endpoint | JSON |

### Authentication Flow
1. **Unauthenticated users** accessing protected routes are redirected to `/login`
2. **Authenticated users** accessing `/login` or `/signup` are redirected to `/dashboard`
3. **Session management** maintains user state across page refreshes
4. **Logout** clears session and redirects to landing page

### Error Handling
- **404 errors** display custom error page with navigation options
- **Authentication errors** redirect to login with flash messages
- **Camera access errors** show user-friendly error messages
- **Database errors** are logged and display generic error messages

## 📖 Usage Guide

### 1. Student Registration
1. Navigate to `http://localhost:5000/register`
2. Fill in student details (Name and Student ID)
3. Click "Start Camera" to activate the webcam
4. Capture 8-10 photos of the student from different angles
   - Ensure good lighting
   - Vary facial expressions slightly
   - Take photos from different angles
5. Click "Register Student" to save the profile

### 2. Taking Attendance
1. Go to the main dashboard at `http://localhost:5000`
2. Click "Start Camera" to begin attendance tracking
3. Students should position themselves in front of the camera
4. The system will automatically recognize faces and update attendance
5. Monitor the real-time counters and student status list
6. Click "Stop Camera" when finished
7. Export attendance report if needed

### 3. Viewing Results
- **Total Students**: Shows total registered students
- **Present**: Number of students detected and recognized
- **Absent**: Students not detected in the current session
- **Recognition Rate**: Percentage of students successfully recognized
- **Student List**: Real-time status of each student (Present/Absent)

## 🏗️ Project Structure

```
Insight/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── attendance.db         # SQLite database (created automatically)
├── templates/
│   ├── index.html        # Main dashboard
│   └── register.html     # Student registration page
└── static/               # Static assets (CSS, JS, images)
```

## 🔧 Configuration

### Camera Settings
The system uses default camera settings, but you can modify them in the JavaScript code:

```javascript
// In templates/index.html and register.html
const stream = await navigator.mediaDevices.getUserMedia({ 
    video: { 
        width: { ideal: 1280 },  // Adjust resolution
        height: { ideal: 720 }
    } 
});
```

### Recognition Sensitivity
Adjust face recognition threshold in `app.py`:

```python
# Line ~120 in app.py
if distance < 0.6:  # Lower = more strict, Higher = more lenient
```

### Recognition Frequency
Change how often the system checks for faces:

```javascript
// In templates/index.html
recognitionInterval = setInterval(async () => {
    // ...
}, 3000); // 3000ms = 3 seconds
```

## 🚨 Troubleshooting

### Common Issues

#### Camera Not Working
- **Issue**: "Camera access denied" error
- **Solution**: 
  - Check browser permissions for camera access
  - Ensure no other application is using the camera
  - Try refreshing the page and allowing camera access

#### Face Recognition Not Working
- **Issue**: Students not being recognized
- **Solutions**:
  - Ensure good lighting conditions
  - Re-register students with more varied photos
  - Check if faces are clearly visible and not obstructed
  - Adjust recognition threshold in code

#### Installation Issues
- **Issue**: `dlib` or `face-recognition` installation fails
- **Solutions**:
  - Install Visual Studio Build Tools (Windows)
  - Install CMake separately
  - Use conda instead of pip: `conda install -c conda-forge dlib`

#### Database Issues
- **Issue**: Database errors or corruption
- **Solution**: Delete `attendance.db` file - it will be recreated automatically

### Performance Optimization

1. **Reduce Image Resolution**: Lower camera resolution for faster processing
2. **Increase Recognition Interval**: Process faces less frequently
3. **Limit Photo Count**: Use fewer photos during registration (minimum 5)
4. **Close Other Applications**: Free up system resources

## 📊 Database Schema

### Students Table
- `id`: Primary key
- `name`: Student full name
- `student_id`: Unique student identifier
- `face_encodings`: JSON array of face encoding vectors
- `created_at`: Registration timestamp

### Attendance Table
- `id`: Primary key
- `student_id`: Foreign key to students
- `date`: Attendance date
- `time`: Attendance time
- `status`: Present/Absent
- `session_id`: Session identifier

### Sessions Table
- `id`: Primary key
- `session_id`: Unique session identifier
- `class_name`: Class or group name
- `date`: Session date
- `start_time`: Session start time
- `end_time`: Session end time
- `total_students`: Total registered students
- `present_students`: Students marked present

## 🔒 Security Considerations

- All data is stored locally - no cloud transmission
- Face encodings are stored as mathematical vectors, not actual images
- Camera access requires explicit user permission
- No personal data is transmitted over the network
- Database is local SQLite file with no external access

## 🚀 Future Enhancements

- [ ] Multiple class support
- [ ] Teacher/Admin role management
- [ ] Advanced reporting and analytics
- [ ] Integration with school management systems
- [ ] Mobile app support
- [ ] Attendance notifications
- [ ] Student engagement detection
- [ ] Backup and restore functionality

## 📝 License

This project is created for educational purposes. Feel free to modify and use according to your needs.

## 🤝 Support

For issues and questions:
1. Check the troubleshooting section above
2. Ensure all dependencies are properly installed
3. Verify camera permissions and functionality
4. Check browser console for error messages

## 📈 System Requirements for Production

For classroom use with 30+ students:
- Intel i5 or AMD Ryzen 5 processor (minimum)
- 8GB RAM (16GB recommended)
- Dedicated graphics card (optional but recommended)
- High-quality webcam (1080p recommended)
- Stable lighting conditions
- Network connection for report export (optional)

---

**Note**: This system is designed for educational environments and should be used in compliance with local privacy laws and institutional policies regarding biometric data collection.