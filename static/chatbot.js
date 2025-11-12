// Chatbot System for INSIGHT Smart Attendance Management
class ChatbotManager {
    constructor() {
        this.isOpen = false;
        this.currentMode = 'guest'; // 'guest' or 'guide'
        this.currentMenu = 'main';
        this.conversationHistory = [];
        this.isTyping = false;
        
        this.init();
    }

    init() {
        this.createChatbotHTML();
        this.bindEvents();
        this.setMode(this.detectMode());
        this.showWelcomeMessage();
    }

    detectMode() {
        // Check if user is logged in by looking for auth indicators
        const isLoggedIn = document.body.classList.contains('authenticated') || 
                          localStorage.getItem('userToken') || 
                          window.location.pathname.includes('dashboard');
        return isLoggedIn ? 'guide' : 'guest';
    }

    createChatbotHTML() {
        const chatbotHTML = `
            <div class="chatbot-container" id="chatbotContainer">
                <button class="chatbot-toggle" id="chatbotToggle" aria-label="Open Chatbot">
                    <i class="fas fa-robot"></i>
                    <div class="chatbot-notification" id="chatbotNotification" style="display: none;">1</div>
                </button>
                
                <div class="chatbot-window" id="chatbotWindow">
                    <div class="chatbot-header">
                        <div class="chatbot-title">
                            <i class="fas fa-robot"></i>
                            <span id="chatbotTitle">INSIGHT Assistant</span>
                        </div>
                        <button class="chatbot-close" id="chatbotClose" aria-label="Close Chatbot">
                            <i class="fas fa-times"></i>
                        </button>
                    </div>
                    
                    <div class="chatbot-messages" id="chatbotMessages">
                        <!-- Messages will be dynamically added here -->
                    </div>
                    
                    <div class="chatbot-options" id="chatbotOptions">
                        <!-- Options will be dynamically added here -->
                    </div>
                    
                    <div class="chatbot-status">
                        <span class="status-online">
                            <i class="fas fa-circle"></i> Online
                        </span>
                    </div>
                </div>
            </div>
        `;

        document.body.insertAdjacentHTML('beforeend', chatbotHTML);
    }

    bindEvents() {
        const toggle = document.getElementById('chatbotToggle');
        const close = document.getElementById('chatbotClose');
        const window = document.getElementById('chatbotWindow');

        toggle.addEventListener('click', () => this.toggleChatbot());
        close.addEventListener('click', () => this.closeChatbot());

        // Close chatbot when clicking outside
        document.addEventListener('click', (e) => {
            if (!e.target.closest('.chatbot-container') && this.isOpen) {
                this.closeChatbot();
            }
        });

        // Keyboard accessibility
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape' && this.isOpen) {
                this.closeChatbot();
            }
        });
    }

    setMode(mode) {
        this.currentMode = mode;
        const container = document.getElementById('chatbotContainer');
        const title = document.getElementById('chatbotTitle');
        
        container.className = `chatbot-container ${mode}-mode`;
        
        if (mode === 'guest') {
            title.textContent = 'INSIGHT Info Assistant';
        } else {
            title.textContent = 'INSIGHT Guide Assistant';
        }
    }

    toggleChatbot() {
        if (this.isOpen) {
            this.closeChatbot();
        } else {
            this.openChatbot();
        }
    }

    openChatbot() {
        const window = document.getElementById('chatbotWindow');
        const notification = document.getElementById('chatbotNotification');
        
        window.classList.add('active', 'opening');
        this.isOpen = true;
        notification.style.display = 'none';
        
        setTimeout(() => {
            window.classList.remove('opening');
        }, 400);

        // Focus management for accessibility
        setTimeout(() => {
            const firstOption = window.querySelector('.chatbot-option');
            if (firstOption) firstOption.focus();
        }, 100);
    }

    closeChatbot() {
        const window = document.getElementById('chatbotWindow');
        window.classList.remove('active');
        this.isOpen = false;
    }

    showWelcomeMessage() {
        const messages = document.getElementById('chatbotMessages');
        let welcomeText = '';
        
        if (this.currentMode === 'guest') {
            welcomeText = `
                <div class="welcome-message">
                    <h4>Welcome to INSIGHT!</h4>
                    <p>I'm here to help you learn about our Smart Attendance Management System. What would you like to know?</p>
                </div>
            `;
        } else {
            welcomeText = `
                <div class="welcome-message">
                    <h4>Welcome back!</h4>
                    <p>I'm your guide assistant. I can help you navigate the system and complete tasks efficiently.</p>
                </div>
            `;
        }
        
        messages.innerHTML = welcomeText;
        this.showMainMenu();
    }

    showMainMenu() {
        this.currentMenu = 'main';
        const options = document.getElementById('chatbotOptions');
        
        let menuOptions = '';
        
        if (this.currentMode === 'guest') {
            menuOptions = `
                <button class="chatbot-option" onclick="chatbot.handleOption('about')">
                    <i class="fas fa-info-circle"></i>
                    About INSIGHT System
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('features')">
                    <i class="fas fa-star"></i>
                    Key Features
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('team')">
                    <i class="fas fa-users"></i>
                    Meet the Team
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('contact')">
                    <i class="fas fa-envelope"></i>
                    Contact Information
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('demo')">
                    <i class="fas fa-play"></i>
                    Request Demo
                </button>
            `;
        } else {
            menuOptions = `
                <button class="chatbot-option" onclick="chatbot.handleOption('register-student')">
                    <i class="fas fa-user-plus"></i>
                    Register New Student
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('start-attendance')">
                    <i class="fas fa-camera"></i>
                    Start Attendance Session
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('create-class')">
                    <i class="fas fa-chalkboard"></i>
                    Create New Class
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('export-reports')">
                    <i class="fas fa-download"></i>
                    Export Reports
                </button>
                <button class="chatbot-option" onclick="chatbot.handleOption('help')">
                    <i class="fas fa-question-circle"></i>
                    System Help
                </button>
            `;
        }
        
        options.innerHTML = menuOptions;
    }

    handleOption(option) {
        this.addUserMessage(this.getOptionText(option));
        
        setTimeout(() => {
            this.showTyping();
            setTimeout(() => {
                this.hideTyping();
                this.processOption(option);
            }, 1500);
        }, 300);
    }

    getOptionText(option) {
        const optionTexts = {
            // Guest mode options
            'about': 'Tell me about INSIGHT System',
            'features': 'What are the key features?',
            'team': 'Who developed this system?',
            'contact': 'How can I contact you?',
            'demo': 'I want to request a demo',
            
            // Guide mode options
            'register-student': 'Help me register a new student',
            'start-attendance': 'Guide me to start attendance',
            'create-class': 'Help me create a new class',
            'export-reports': 'Show me how to export reports',
            'help': 'I need system help',
            
            // Sub-options
            'back': 'Go back to main menu'
        };
        
        return optionTexts[option] || option;
    }

    processOption(option) {
        switch (option) {
            case 'about':
                this.showAboutInfo();
                break;
            case 'features':
                this.showFeatures();
                break;
            case 'team':
                this.showTeamInfo();
                break;
            case 'contact':
                this.showContactInfo();
                break;
            case 'demo':
                this.showDemoRequest();
                break;
            case 'register-student':
                this.showRegisterStudentGuide();
                break;
            case 'start-attendance':
                this.showAttendanceGuide();
                break;
            case 'create-class':
                this.showCreateClassGuide();
                break;
            case 'export-reports':
                this.showExportGuide();
                break;
            case 'help':
                this.showSystemHelp();
                break;
            case 'back':
                this.showMainMenu();
                break;
            default:
                this.addBotMessage("I'm sorry, I didn't understand that option. Please try again.");
                this.showMainMenu();
        }
    }

    showAboutInfo() {
        const message = `
            INSIGHT is a cutting-edge Smart Attendance Management System that uses AI-powered face recognition technology. 
            
            Our system provides:
            • 99.9% accuracy in face recognition
            • Real-time attendance tracking
            • Comprehensive analytics and reporting
            • Secure and reliable data management
            
            Built by a dedicated team of developers, INSIGHT revolutionizes how educational institutions manage attendance.
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showFeatures() {
        const message = `
            🎯 **Key Features of INSIGHT:**
            
            **AI Face Recognition**
            • Advanced deep learning algorithms
            • Real-time detection and verification
            • High accuracy even in varying lighting
            
            **Real-time Analytics**
            • Live attendance monitoring
            • Instant reports and insights
            • Trend analysis and predictions
            
            **Student Management**
            • Easy registration process
            • Comprehensive student profiles
            • Bulk operations support
            
            **Security & Privacy**
            • Encrypted data storage
            • GDPR compliant
            • Role-based access control
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showTeamInfo() {
        const message = `
            👥 **Meet the INSIGHT Development Team:**
            
            **Ebrahim Naser Alnuaime** - ID: 2014023400
            Role: Team Leader & Tech Lead
            
            **Easa Mohammed Alawadhi** - ID: 2013205696
            Role: Developer & Communications
            
            **Hamad Sari Alketbi** - ID: 2012017156
            Role: Color Designer & Data Manager
            
            **Ali Omar Alteniji** - ID: 2012040155
            Role: Tester & Designer
            
            Our diverse team brings together expertise in AI, software development, design, and quality assurance to deliver this innovative solution.
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showContactInfo() {
        const message = `
            📧 **Contact Information:**
            
            For inquiries about INSIGHT system:
            
            **Email:** insightatsrak@gmail.com
            **Phone:** +971 56 393 3352
            **Office Hours:** Sunday - Thursday, 9:00 AM - 5:00 PM
            
            **Technical Support:**
            Available 24/7 through our online portal
            
            **Demo Requests:**
            Schedule a personalized demonstration of our system capabilities.
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showDemoRequest() {
        const message = `
            🎬 **Request a Demo:**
            
            Thank you for your interest in INSIGHT! 
            
            To schedule a personalized demo:
            1. Contact us via email: insightatsrak@gmail.com
            2. Include your organization details
            3. Specify your preferred time slot
            4. Mention specific features you'd like to see
            
            Our team will respond within 24 hours to arrange your demo session.
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showRegisterStudentGuide() {
        const message = `
            👤 **Student Registration Guide:**
            
            1. Navigate to "Register Student" page
            2. Fill in student details (Name, ID, Class)
            3. Ensure good lighting for photo capture
            4. Click "Start Auto Capture" 
            5. System will take multiple photos automatically
            6. Review and confirm registration
            
            **Tips:**
            • Use proper lighting
            • Ensure student faces camera directly
            • Remove glasses if possible for better recognition
        `;
        
        this.addBotMessage(message);
        this.showGuideOptions('register');
    }

    showAttendanceGuide() {
        const message = `
            📹 **Start Attendance Session:**
            
            1. Go to Dashboard
            2. Click "Start Session" button
            3. Select the class for attendance
            4. Position camera to capture student faces
            5. System will automatically detect and mark attendance
            6. Monitor real-time results on screen
            7. End session when complete
            
            **Best Practices:**
            • Ensure good room lighting
            • Position camera at eye level
            • Allow students to look at camera briefly
        `;
        
        this.addBotMessage(message);
        this.showGuideOptions('attendance');
    }

    showCreateClassGuide() {
        const message = `
            🏫 **Create New Class:**
            
            1. Navigate to "Classes" page
            2. Click "Create New Class" button
            3. Enter class details:
               • Class Name
               • Subject
               • Schedule
               • Room Number
            4. Add enrolled students (optional)
            5. Save class configuration
            
            **Note:** You can add students to classes later through the Students page.
        `;
        
        this.addBotMessage(message);
        this.showGuideOptions('class');
    }

    showExportGuide() {
        const message = `
            📊 **Export Reports:**
            
            1. Go to Analytics page
            2. Select report type:
               • Daily Attendance
               • Weekly Summary
               • Monthly Report
               • Custom Date Range
            3. Choose export format (PDF/CSV)
            4. Click "Export" button
            5. Download will start automatically
            
            **Available Reports:**
            • Individual student attendance
            • Class-wise statistics
            • Trend analysis
            • Detailed logs
        `;
        
        this.addBotMessage(message);
        this.showGuideOptions('export');
    }

    showSystemHelp() {
        const message = `
            ❓ **System Help Topics:**
            
            Choose a topic for detailed assistance:
        `;
        
        this.addBotMessage(message);
        this.showHelpOptions();
    }

    showGuideOptions(context) {
        const options = document.getElementById('chatbotOptions');
        let contextOptions = '';
        
        switch (context) {
            case 'register':
                contextOptions = `
                    <button class="chatbot-option" onclick="chatbot.navigateToPage('/register-student')">
                        <i class="fas fa-arrow-right"></i>
                        Go to Register Student Page
                    </button>
                `;
                break;
            case 'attendance':
                contextOptions = `
                    <button class="chatbot-option" onclick="chatbot.navigateToPage('/dashboard')">
                        <i class="fas fa-arrow-right"></i>
                        Go to Dashboard
                    </button>
                `;
                break;
            case 'class':
                contextOptions = `
                    <button class="chatbot-option" onclick="chatbot.navigateToPage('/classes')">
                        <i class="fas fa-arrow-right"></i>
                        Go to Classes Page
                    </button>
                `;
                break;
            case 'export':
                contextOptions = `
                    <button class="chatbot-option" onclick="chatbot.navigateToPage('/analytics')">
                        <i class="fas fa-arrow-right"></i>
                        Go to Analytics Page
                    </button>
                `;
                break;
        }
        
        contextOptions += `
            <button class="chatbot-back-btn" onclick="chatbot.handleOption('back')">
                <i class="fas fa-arrow-left"></i>
                Back to Main Menu
            </button>
        `;
        
        options.innerHTML = contextOptions;
    }

    showHelpOptions() {
        const options = document.getElementById('chatbotOptions');
        options.innerHTML = `
            <button class="chatbot-option" onclick="chatbot.showTroubleshooting()">
                <i class="fas fa-wrench"></i>
                Troubleshooting
            </button>
            <button class="chatbot-option" onclick="chatbot.showFAQ()">
                <i class="fas fa-question"></i>
                Frequently Asked Questions
            </button>
            <button class="chatbot-option" onclick="chatbot.showKeyboardShortcuts()">
                <i class="fas fa-keyboard"></i>
                Keyboard Shortcuts
            </button>
            <button class="chatbot-back-btn" onclick="chatbot.handleOption('back')">
                <i class="fas fa-arrow-left"></i>
                Back to Main Menu
            </button>
        `;
    }

    showBackOption() {
        const options = document.getElementById('chatbotOptions');
        options.innerHTML = `
            <button class="chatbot-back-btn" onclick="chatbot.handleOption('back')">
                <i class="fas fa-arrow-left"></i>
                Back to Main Menu
            </button>
        `;
    }

    navigateToPage(url) {
        this.addBotMessage(`Navigating to ${url}...`);
        setTimeout(() => {
            window.location.href = url;
        }, 1000);
    }

    addUserMessage(text) {
        const messages = document.getElementById('chatbotMessages');
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message user';
        messageDiv.textContent = text;
        messages.appendChild(messageDiv);
        this.scrollToBottom();
    }

    addBotMessage(text) {
        const messages = document.getElementById('chatbotMessages');
        const messageDiv = document.createElement('div');
        messageDiv.className = 'message bot';
        messageDiv.innerHTML = text.replace(/\n/g, '<br>');
        messages.appendChild(messageDiv);
        this.scrollToBottom();
    }

    showTyping() {
        const messages = document.getElementById('chatbotMessages');
        const typingDiv = document.createElement('div');
        typingDiv.className = 'chatbot-typing';
        typingDiv.id = 'typingIndicator';
        typingDiv.innerHTML = `
            <span>Assistant is typing</span>
            <div class="typing-dots">
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
                <div class="typing-dot"></div>
            </div>
        `;
        messages.appendChild(typingDiv);
        this.scrollToBottom();
        this.isTyping = true;
    }

    hideTyping() {
        const typingIndicator = document.getElementById('typingIndicator');
        if (typingIndicator) {
            typingIndicator.remove();
        }
        this.isTyping = false;
    }

    scrollToBottom() {
        const messages = document.getElementById('chatbotMessages');
        messages.scrollTop = messages.scrollHeight;
    }

    showNotification() {
        const notification = document.getElementById('chatbotNotification');
        notification.style.display = 'flex';
    }

    // Additional helper methods for specific help topics
    showTroubleshooting() {
        const message = `
            🔧 **Common Troubleshooting:**
            
            **Camera Issues:**
            • Check camera permissions in browser
            • Ensure camera is not used by other apps
            • Try refreshing the page
            
            **Recognition Problems:**
            • Improve lighting conditions
            • Clean camera lens
            • Re-register student photos
            
            **Performance Issues:**
            • Close unnecessary browser tabs
            • Check internet connection
            • Clear browser cache
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showFAQ() {
        const message = `
            ❓ **Frequently Asked Questions:**
            
            **Q: How accurate is the face recognition?**
            A: Our system achieves 99.9% accuracy under normal conditions.
            
            **Q: Can it work in low light?**
            A: Yes, but optimal lighting improves accuracy significantly.
            
            **Q: How many students can be registered?**
            A: The system supports unlimited student registrations.
            
            **Q: Is the data secure?**
            A: Yes, all data is encrypted and stored securely.
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }

    showKeyboardShortcuts() {
        const message = `
            ⌨️ **Keyboard Shortcuts:**
            
            **Global Shortcuts:**
            • Ctrl + D: Open Dashboard
            • Ctrl + R: Register Student
            • Ctrl + A: Analytics Page
            • Ctrl + S: Start Attendance
            
            **Navigation:**
            • Tab: Navigate between elements
            • Enter: Activate buttons
            • Escape: Close modals/chatbot
            
            **Camera Controls:**
            • Space: Capture photo
            • C: Toggle camera
        `;
        
        this.addBotMessage(message);
        this.showBackOption();
    }
}

// Initialize chatbot when DOM is loaded
let chatbot;
document.addEventListener('DOMContentLoaded', function() {
    chatbot = new ChatbotManager();
});

// Export for global access
window.chatbot = chatbot;