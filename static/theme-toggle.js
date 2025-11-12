// INSIGHT - Theme Toggle System

class ThemeManager {
    constructor() {
        this.currentTheme = localStorage.getItem('insight-theme') || 'dark';
        this.init();
    }

    init() {
        this.applyTheme(this.currentTheme);
        this.createToggleButton();
        this.bindEvents();
    }

    applyTheme(theme) {
        const body = document.body;
        // Clear existing theme classes
        body.classList.remove('light-theme', 'red-theme', 'alt-dark-theme', 'dark-theme');

        // Apply selected theme
        if (theme === 'light') {
            body.classList.add('light-theme');
        } else if (theme === 'red') {
            body.classList.add('red-theme');
        } else if (theme === 'alt-dark') {
            body.classList.add('alt-dark-theme');
        } else if (theme === 'dark') {
            body.classList.add('dark-theme');
        }

        this.currentTheme = theme;
        localStorage.setItem('insight-theme', theme);

        // Update toggle button
        this.updateToggleButton();
    }

    createToggleButton() {
        // Check if toggle already exists
        if (document.querySelector('.theme-toggle')) return;

        const toggle = document.createElement('button');
        toggle.className = 'theme-toggle';
        toggle.innerHTML = `
            <span class="icon">🌙</span>
            <span class="text">Dark</span>
        `;
        toggle.setAttribute('aria-label', 'Toggle theme');
        toggle.setAttribute('title', 'Switch between light and dark theme');
        
        document.body.appendChild(toggle);
        
        toggle.addEventListener('click', () => this.toggleTheme());
    }

    updateToggleButton() {
        const toggle = document.querySelector('.theme-toggle');
        if (!toggle) return;

        const icon = toggle.querySelector('.icon');
        const text = toggle.querySelector('.text');

        if (this.currentTheme === 'light') {
            icon.textContent = '☀️';
            text.textContent = 'Light';
            toggle.setAttribute('aria-label', 'Switch theme');
        } else if (this.currentTheme === 'red') {
            icon.textContent = '🔴';
            text.textContent = 'Crimson';
            toggle.setAttribute('aria-label', 'Switch theme');
        } else if (this.currentTheme === 'alt-dark') {
            icon.textContent = '💠';
            text.textContent = 'Cyan Dark';
            toggle.setAttribute('aria-label', 'Switch theme');
        } else {
            icon.textContent = '🌙';
            text.textContent = 'Dark';
            toggle.setAttribute('aria-label', 'Switch theme');
        }
    }

    toggleTheme() {
        const themes = ['dark', 'light', 'red', 'alt-dark'];
        const idx = themes.indexOf(this.currentTheme);
        const next = themes[(idx + 1) % themes.length] || 'dark';
        this.applyTheme(next);
        
        // Add animation feedback
        const toggle = document.querySelector('.theme-toggle');
        if (toggle) {
            toggle.style.transform = 'scale(0.95)';
            setTimeout(() => {
                toggle.style.transform = 'scale(1)';
            }, 150);
        }
    }

    bindEvents() {
        // Listen for system theme changes
        if (window.matchMedia) {
            const mediaQuery = window.matchMedia('(prefers-color-scheme: dark)');
            mediaQuery.addListener((e) => {
                if (!localStorage.getItem('insight-theme')) {
                    this.applyTheme(e.matches ? 'dark' : 'light');
                }
            });
        }

        // Keyboard shortcut (Ctrl/Cmd + Shift + T)
        document.addEventListener('keydown', (e) => {
            if ((e.ctrlKey || e.metaKey) && e.shiftKey && e.key === 'T') {
                e.preventDefault();
                this.toggleTheme();
            }
        });
    }

    // Public method to get current theme
    getCurrentTheme() {
        return this.currentTheme;
    }

    // Public method to set theme programmatically
    setTheme(theme) {
        if (theme === 'light' || theme === 'dark') {
            this.applyTheme(theme);
        }
    }
}

// Toast Notification System
class ToastManager {
    constructor() {
        this.container = this.createContainer();
    }

    createContainer() {
        let container = document.querySelector('.toast-container');
        if (!container) {
            container = document.createElement('div');
            container.className = 'toast-container';
            container.style.cssText = `
                position: fixed;
                top: 20px;
                right: 20px;
                z-index: 9999;
                max-width: 400px;
                pointer-events: none;
            `;
            document.body.appendChild(container);
        }
        return container;
    }

    show(message, type = 'info', duration = 5000) {
        const toast = document.createElement('div');
        toast.className = `toast ${type}`;
        toast.style.cssText = `
            pointer-events: auto;
            transform: translateX(100%);
            transition: transform 0.3s ease;
        `;
        
        const icon = this.getIcon(type);
        toast.innerHTML = `
            <div style="display: flex; align-items: center; gap: 12px;">
                <span style="font-size: 18px;">${icon}</span>
                <span style="flex: 1;">${message}</span>
                <button onclick="this.parentElement.parentElement.remove()" 
                        style="background: none; border: none; color: inherit; cursor: pointer; font-size: 18px; padding: 0; margin-left: 8px;">×</button>
            </div>
        `;

        this.container.appendChild(toast);

        // Animate in
        setTimeout(() => {
            toast.style.transform = 'translateX(0)';
        }, 10);

        // Auto remove
        if (duration > 0) {
            setTimeout(() => {
                this.remove(toast);
            }, duration);
        }

        return toast;
    }

    remove(toast) {
        if (toast && toast.parentElement) {
            toast.style.transform = 'translateX(100%)';
            setTimeout(() => {
                if (toast.parentElement) {
                    toast.parentElement.removeChild(toast);
                }
            }, 300);
        }
    }

    getIcon(type) {
        const icons = {
            success: '✅',
            error: '❌',
            warning: '⚠️',
            info: 'ℹ️'
        };
        return icons[type] || icons.info;
    }

    // Convenience methods
    success(message, duration) {
        return this.show(message, 'success', duration);
    }

    error(message, duration) {
        return this.show(message, 'error', duration);
    }

    warning(message, duration) {
        return this.show(message, 'warning', duration);
    }

    info(message, duration) {
        return this.show(message, 'info', duration);
    }
}

// Loading Overlay System
class LoadingManager {
    constructor() {
        this.overlay = null;
    }

    show(message = 'Loading...') {
        this.hide(); // Remove existing overlay

        this.overlay = document.createElement('div');
        this.overlay.className = 'loading-overlay';
        this.overlay.style.cssText = `
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(18, 18, 18, 0.8);
            backdrop-filter: blur(10px);
            display: flex;
            align-items: center;
            justify-content: center;
            z-index: 10000;
            color: #E5E7EB;
        `;

        this.overlay.innerHTML = `
            <div style="text-align: center;">
                <div style="width: 50px; height: 50px; border: 3px solid #374151; border-top: 3px solid #14B8A6; border-radius: 50%; animation: spin 1s linear infinite; margin: 0 auto 20px;"></div>
                <div style="font-size: 16px; font-weight: 500;">${message}</div>
            </div>
        `;

        // Add spin animation
        const style = document.createElement('style');
        style.textContent = `
            @keyframes spin {
                0% { transform: rotate(0deg); }
                100% { transform: rotate(360deg); }
            }
        `;
        document.head.appendChild(style);

        document.body.appendChild(this.overlay);
    }

    hide() {
        if (this.overlay && this.overlay.parentElement) {
            this.overlay.parentElement.removeChild(this.overlay);
            this.overlay = null;
        }
    }
}

// Initialize systems when DOM is ready
document.addEventListener('DOMContentLoaded', function() {
    // Initialize theme manager
    window.themeManager = new ThemeManager();
    
    // Initialize toast manager
    window.toast = new ToastManager();
    
    // Initialize loading manager
    window.loading = new LoadingManager();
    
    // Add global error handler
    window.addEventListener('error', function(e) {
        console.error('Global error:', e.error);
        window.toast.error('An unexpected error occurred. Please try again.');
    });
    
    // Add unhandled promise rejection handler
    window.addEventListener('unhandledrejection', function(e) {
        console.error('Unhandled promise rejection:', e.reason);
        window.toast.error('A network error occurred. Please check your connection.');
    });
});

// Export for use in other scripts
if (typeof module !== 'undefined' && module.exports) {
    module.exports = { ThemeManager, ToastManager, LoadingManager };
}