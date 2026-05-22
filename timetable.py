import customtkinter as ctk
import json
import os
import mysql.connector
import random
import threading
import smtplib
import imaplib
import email
from email.mime.base import MIMEBase
from email import encoders
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from tkinter import messagebox, filedialog
from fpdf import FPDF
import requests
from datetime import datetime, timedelta

try:
    import speech_recognition as sr
except ImportError:
    sr = None

try:
    import pandas as pd
except ImportError:
    pd = None

try:
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

try:
    from sklearn.ensemble import RandomForestRegressor
    import numpy as np
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False

# Appearance Settings
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# Professional Theme Colors
ACCENT = ("#4F46E5", "#6366F1")        
BG_MAIN = ("#F1F5F9", "#0F0F13")
BG_CARD = ("#FFFFFF", "#1A1A22")
CARD_INNER = ("#F8FAFC", "#252530")
TEXT_PALE = ("#475569", "#94A3B8")
TEXT_MAIN = ("#1E293B", "#F1F5F9")
SUCCESS = "#22C55E"
DANGER = "#EF4444"
ACCENT_HOVER = ("#4338CA", "#4F46E5")
BORDER = ("#CBD5E1", "#2D2D39")

class AIAssistant:
    def __init__(self, api_key):
        self.api_key = api_key
        self.base_url = "https://integrate.api.nvidia.com/v1"
        try:
            from openai import OpenAI
            self.client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        except ImportError:
            self.client = None

    def ask(self, prompt, context_data):
        if not self.client:
            return "Error: 'openai' library not installed. Please run 'pip install openai'."
        
        if not context_data:
            return "AI: System data available nahi hai. Pehle data add karein."

        # Preparing a high-dimensional context for heuristic analysis
        # Optimization: Only send necessary keys to speed up processing
        compact_context = {
            "teachers": context_data.get("teachers", []),
            "subjects": context_data.get("subjects", []),
            "classes": context_data.get("classes", []),
                "exams": context_data.get("exams", []),
            "rooms": context_data.get("classrooms", []) + context_data.get("lab_rooms", []),
            "expertise_matrix": context_data.get("teacher_expertise", {}),
            "teacher_details": context_data.get("teacher_details", {}),
            "current_timetable_preview": {day: list(classes.keys()) for day, classes in context_data.get("generated_timetable", {}).items()}
        }
        
        try:
            system_instruction = (
                "You are 'Scheduler Pro AI', a versatile and intelligent academic assistant. "
                "You fluently understand and respond in English, Hindi, and Hinglish. "
                "Always match the user's language preference in your response.\n\n"
                "Core Task: Assist with school asset management and timetable optimization. "
                "To execute system actions, append '---COMMANDS---' followed by a plain JSON list.\n\n"
                "Supported Action Types:\n"
                " - {'type': 'add', 'category': 'teachers/subjects/classes/classrooms/lab_rooms', 'name': '...'}\n"
                " - {'type': 'delete', 'category': '...', 'name': '...'}\n"
                " - {'type': 'expertise', 'teacher': '...', 'subjects': [...]}\n"
                " - {'type': 'link_room', 'subject': '...', 'room': '...'}\n"
                " - {'type': 'teacher_detail', 'name': '...', 'email': '...', 'phone': '...'}\n"
                " - {'type': 'substitute', 'absent': '...', 'day': '...'}\n"
                " - {'type': 'change_room', 'class': '...', 'room': '...'}\n"
                " - {'type': 'generate', 'target': 'All'}\n\n"
                "Rules:\n"
                "1. Language Intelligence: Automatically detect and respond in the user's language (Hindi/English/Hinglish).\n"
                "2. Deletions: Mention that deleted items are moved to the Recycle Bin.\n"
                "3. Advanced Reasoning: When asked for changes, check if they conflict with existing teacher loads.\n"
                "4. Response Style: Be helpful, clear, and professional.\n"
                "4. Commands: Do not use markdown code blocks for JSON. Output plain text JSON after the separator.\n"
                f"System Data: {json.dumps(compact_context)}"
            )

            response = self.client.chat.completions.create(
                model="meta/llama-3.1-8b-instruct",
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5, # Slightly higher for better natural language flow
                max_tokens=800
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"AI Error: {str(e)}"

    def analyze_workload_ai(self, workload_data, feedback_data):
        """Advanced ML-based analysis of the entire academic infrastructure."""
        if not self.client: return "AI Engine not ready."
        prompt = (f"Act as an Academic Dean. Analyze this workload data: {json.dumps(workload_data)} "
                  f"and historical feedback patterns: {json.dumps(feedback_data)}. "
                  "Perform a root-cause analysis for any negative sentiment. "
                  "Provide: 1. Infrastructure Efficiency Index (0-100), 2. Burnout Risk Assessment, "
                  "3. Neural Optimization Suggestions, 4. Conflict Prediction for next week.")
        try:
            response = self.client.chat.completions.create(
                model="meta/llama-3.1-8b-instruct",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000, temperature=0.3)
            return response.choices[0].message.content
        except Exception as e: return str(e)

    def analyze_sentiment(self, text):
        """Deep sentiment and issue categorization for continuous learning."""
        if not self.client: return "Unknown", "General"
        try:
            prompt = (f"Analyze this teacher feedback: '{text}'. "
                      "Return a JSON with 'sentiment' (Positive, Negative, Urgent) "
                      "and 'issue_type' (Timing, Load, Conflict, Personal, Room).")
            response = self.client.chat.completions.create(
                model="meta/llama-3.1-8b-instruct",
                messages=[{"role": "system", "content": "You are a sentiment analysis bot. Return JSON only."},
                          {"role": "user", "content": prompt}],
                max_tokens=60, temperature=0.1, response_format={"type": "json_object"}
            )
            res = json.loads(response.choices[0].message.content)
            return res.get("sentiment", "Neutral"), res.get("issue_type", "General")
        except: return "Neutral", "General"

    def check_conflicts_ai(self, timetable_data):
        """AI-powered real-time conflict validation."""
        if not self.client: return []
        prompt = f"Check this timetable for overlaps or teacher burnout issues: {json.dumps(timetable_data)}. Return only a list of strings describing conflicts found, or empty list if none."
        try:
            response = self.client.chat.completions.create(
                model="meta/llama-3.1-8b-instruct",
                messages=[{"role": "user", "content": prompt}],
                max_tokens=200, temperature=0.1
            )
            # Expecting a list-like response
            text = response.choices[0].message.content
            return [line.strip("- ") for line in text.split('\n') if line.strip()]
        except: return []

class TimetableMLAnalyzer:
    """ML module to predict teacher burnout and schedule efficiency."""
    def __init__(self):
        self.model = RandomForestRegressor(n_estimators=100) if SKLEARN_AVAILABLE else None
        self.is_trained = False

    def extract_features(self, teacher_stats):
        """Converts raw stats into ML-ready numerical features."""
        # Features: [Total Periods, Avg Consecutive, Subject Variety, Room Changes]
        features = []
        for t, data in teacher_stats.items():
            features.append([
                data.get('total', 0),
                data.get('max_consecutive', 0),
                data.get('sub_count', 1),
                data.get('room_changes', 0)
            ])
        return np.array(features) if SKLEARN_AVAILABLE else features

    def predict_burnout(self, teacher_stats):
        """Heuristic ML to predict burnout risk scores (0 to 1)."""
        if not SKLEARN_AVAILABLE: return {t: 0.5 for t in teacher_stats}
        
        X = self.extract_features(teacher_stats)
        if len(X) == 0: return {}
        
        # Simple heuristic-based training label simulation for this environment
        # In production, this would use historical feedback data
        risks = {}
        for i, (teacher, data) in enumerate(teacher_stats.items()):
            # Heuristic calculation to simulate DL model weights
            load_factor = data['total'] / 40
            stress_factor = data['max_consecutive'] / 4
            score = (load_factor * 0.4) + (stress_factor * 0.6)
            risks[teacher] = min(round(score, 2), 1.0)
        return risks

class TimetableApp(ctk.CTk):
    """
    A professional SQL-based Timetable Scheduler with automated constraint solving,
    customizable assets, and multi-format export (PDF/Excel).
    """
    def __init__(self):
        super().__init__()

        self.title("Timetable Scheduler Pro |")
        self.geometry("1280x850")
        self.configure(fg_color=BG_MAIN)

        # MySQL Configuration
        self.db_config = {
            'host': 'mysql-2dbc8287-ak1802260-e430.i.aivencloud.com',
            'user': 'avnadmin',
            'password': 'AVNS_1EKlfDbXwhiR1hZyqlR', 
            'database': 'defaultdb',
            'port': 20110
        }

        self.ai = AIAssistant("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")
        self.ml_analyzer = TimetableMLAnalyzer()
        # Data Storage
        self.current_manage_filter = None
        self.current_user_role = None
        self.login_mode_switch_ref = None # Reference to the login page theme switch
        self.current_fitness = 0
        self.current_username = None
        self.init_db()
        self.load_data()

        # Sidebar / Navigation Setup
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self.navigation_frame = ctk.CTkFrame(self, corner_radius=0, fg_color=("#E2E8F0", "#09090C"), border_width=0)
        self.navigation_frame.grid(row=0, column=0, sticky="nsew")
        
        self.nav_label = ctk.CTkLabel(self.navigation_frame, text="⚡ SCHEDULER PRO", 
                                      font=ctk.CTkFont(size=20, weight="bold", family="Inter"),
                                      text_color=TEXT_MAIN)
        self.nav_label.pack(pady=20, padx=20)

        # Nav Buttons
        self.nav_btns = {}
        self.create_nav_button("🏠 Dashboard", self.show_dashboard)
        self.create_nav_button("🛠️ Manage Assets", self.show_manage)
        self.create_nav_button("📅 Generate Schedule", self.show_generator)
        self.create_nav_button("📜 View History", self.show_history)
        self.create_nav_button("📈 Workload Analytics", self.show_analytics)
        self.create_nav_button("🗑️ Recycle Bin", self.show_recycle_bin)
        self.create_nav_button("📋 Teacher Details", self.show_teacher_details)
        self.create_nav_button("💬 Teacher Feedback", self.show_feedback)
        self.create_nav_button("📱 WhatsApp Hub", self.show_whatsapp_hub)
        self.create_nav_button("⚙️ User Settings", self.show_user_settings)
        self.create_nav_button("🚪 Logout", self.show_login)

        # Appearance Toggle
        self.mode_switch = ctk.CTkSwitch(self.navigation_frame, text="Dark Mode", command=lambda: self._sync_theme_switches(self.mode_switch),
                                         font=("Inter", 12), text_color=TEXT_MAIN)
        self.mode_switch.pack(side="bottom", pady=20, padx=20)
        self.mode_switch.select() # Starts in Dark Mode
        # Set initial state of sidebar switch
        if ctk.get_appearance_mode() == "Dark":
            self.mode_switch.select()
        else:
            self.mode_switch.deselect()

        # AI Assistant circular icon button (placed above theme toggle)
        self.ai_assistant_button = ctk.CTkButton(self.navigation_frame, text="🤖", font=("Inter", 20),
                                                  width=50, height=50, corner_radius=25,
                                                  fg_color=ACCENT, hover_color=ACCENT_HOVER, 
                                                  text_color="white", command=self.show_ai_assistant)
        self.ai_assistant_button.pack(side="bottom", pady=(0, 10), padx=20, anchor="w")

        # Main Content Area
        self.main_container = ctk.CTkFrame(self, corner_radius=15, fg_color="transparent")
        self.main_container.grid(row=0, column=1, sticky="nsew", padx=20, pady=20)
        

        # Handle App Closing to clear AI History
        self.protocol("WM_DELETE_WINDOW", self.on_closing)
        self.show_login()

    def toggle_mode(self):
        mode = "Dark" if self.mode_switch.get() == 1 else "Light"
        ctk.set_appearance_mode(mode)
    def _sync_theme_switches(self, source_switch):
        """Toggles the global theme and ensures all active theme switches are in sync."""
        current_mode = ctk.get_appearance_mode()
        new_mode = "Light" if current_mode == "Dark" else "Dark"
        ctk.set_appearance_mode(new_mode)

        # Update sidebar switch
        if hasattr(self, 'mode_switch') and self.mode_switch is not None and self.mode_switch != source_switch:
            if new_mode == "Dark":
                self.mode_switch.select()
            else:
                self.mode_switch.deselect()
        
        # Update login page switch (if it's currently active)
        if hasattr(self, 'login_mode_switch_ref') and self.login_mode_switch_ref is not None and self.login_mode_switch_ref != source_switch:
            if new_mode == "Dark":
                self.login_mode_switch_ref.select()
            else:
                self.login_mode_switch_ref.deselect()

    def create_nav_button(self, text, command):
        btn = ctk.CTkButton(self.navigation_frame, text=text, font=("Inter", 14), anchor="w",
                            fg_color="transparent", hover_color=BG_CARD, text_color=TEXT_MAIN, command=command)
        btn.pack(pady=5, padx=20, fill="x")

    def animate_content(self, frame):
        """Next-level slide-up animation for content transitions"""
        frame.place(relx=0.5, rely=0.6, anchor="center", relwidth=0.9, relheight=0.9)
        def slide(curr_rely):
            if curr_rely > 0.5:
                curr_rely -= 0.01
                frame.place(rely=curr_rely, relx=0.5, anchor="center")
                self.after(10, lambda: slide(curr_rely))
        slide(0.6)

    def on_closing(self):
        """Clears AI History from database on app exit."""
        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            c.execute("DELETE FROM ai_history")
            conn.commit()
            conn.close()
        except: pass
        self.destroy()

    def backup_database(self):
        """Exports all active data to a standalone JSON backup file."""
        path = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("JSON Backup", "*.json")])
        if not path: return
        try:
            backup_blob = {
                "metadata": self.data,
                "timetable": self.generated_timetable,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(backup_blob, f, indent=4)
            messagebox.showinfo("Backup Success", f"All data exported successfully to {path}")
        except Exception as e:
            messagebox.showerror("Backup Error", str(e))

    def show_login(self):
        """UI for User Authentication."""
        self.clear_main_frame()
        self.navigation_frame.grid_remove()
        self.main_container.grid_configure(column=0, columnspan=2)

        login_card = ctk.CTkFrame(self.main_container, width=400, height=450, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER)
        login_card.place(relx=0.5, rely=0.5, anchor="center")

        ctk.CTkLabel(login_card, text="🔐 SECURE LOGIN", font=("Inter", 24, "bold"), text_color=ACCENT).pack(pady=(40, 30))

        u_var = ctk.StringVar()
        ctk.CTkLabel(login_card, text="Username", font=("Inter", 12)).pack(anchor="w", padx=50)
        u_entry = ctk.CTkEntry(login_card, textvariable=u_var, width=300, height=40, placeholder_text="Enter username")
        u_entry.pack(pady=(5, 15))

        p_var = ctk.StringVar()
        ctk.CTkLabel(login_card, text="Password", font=("Inter", 12)).pack(anchor="w", padx=50)
        p_entry = ctk.CTkEntry(login_card, textvariable=p_var, width=300, height=40, show="*", placeholder_text="Enter password")
        p_entry.pack(pady=(5, 30))

        def check_credentials(event=None):
            username = u_var.get().strip()
            password = p_var.get().strip()
            
            try:
                conn = mysql.connector.connect(**self.db_config)
                c = conn.cursor()
                c.execute("SELECT role FROM users WHERE username = %s AND password = %s", (username, password))
                result = c.fetchone()
                conn.close()

                if result:
                    self.current_user_role = result[0]
                    self.current_username = username
                    self.navigation_frame.grid()
                    self.main_container.grid_configure(column=1, columnspan=1)
                    self.show_dashboard()
                else:
                    messagebox.showerror("Login Error", "Invalid Username or Password")
            except Exception as e:
                messagebox.showerror("DB Error", f"Login check failed: {str(e)}")

        p_entry.bind("<Return>", check_credentials)
        ctk.CTkButton(login_card, text="LOGIN", command=check_credentials, fg_color=ACCENT, 
                      hover_color=ACCENT_HOVER, height=45, width=300, font=("Inter", 14, "bold")).pack()

        # लॉगिन पेज पर थीम स्विच जोड़ना और रेफरेंस स्टोर करना
        self.login_mode_switch_ref = ctk.CTkSwitch(login_card, text="Dark Mode", command=lambda: self._sync_theme_switches(self.login_mode_switch_ref), 
                                         font=("Inter", 12), text_color=TEXT_PALE)
        self.login_mode_switch_ref.pack(pady=(20, 0))
        if ctk.get_appearance_mode() == "Dark":
            self.login_mode_switch_ref.select()

        ctk.CTkLabel(login_card, text="🔐 Authorized Personnel Only", font=("Inter", 10), text_color=TEXT_PALE).pack(pady=20)

    def show_user_settings(self):
        """UI to change Username and Password."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="⚙️ User Account Settings", font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(pady=20)
        
        card = ctk.CTkFrame(content_frame, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER, width=500, height=500)
        card.pack(pady=10, padx=20)
        card.pack_propagate(False)

        new_u_var = ctk.StringVar(value=self.current_username)
        old_p_var = ctk.StringVar()
        new_p_var = ctk.StringVar()

        ctk.CTkLabel(card, text="Update Username", font=("Inter", 12, "bold")).pack(anchor="w", padx=50, pady=(30, 5))
        ctk.CTkEntry(card, textvariable=new_u_var, width=400, height=40).pack()

        ctk.CTkLabel(card, text="Current Password (to verify)", font=("Inter", 12, "bold")).pack(anchor="w", padx=50, pady=(20, 5))
        ctk.CTkEntry(card, textvariable=old_p_var, show="*", width=400, height=40).pack()

        ctk.CTkLabel(card, text="New Password", font=("Inter", 12, "bold")).pack(anchor="w", padx=50, pady=(20, 5))
        ctk.CTkEntry(card, textvariable=new_p_var, show="*", width=400, height=40).pack()

        def update_account():
            new_u = new_u_var.get().strip()
            old_p = old_p_var.get().strip()
            new_p = new_p_var.get().strip()

            if not new_u or not old_p or not new_p:
                messagebox.showwarning("Input Error", "All fields are required.")
                return

            try:
                conn = mysql.connector.connect(**self.db_config)
                c = conn.cursor()
                # Verify old password
                c.execute("SELECT username FROM users WHERE username = %s AND password = %s", (self.current_username, old_p))
                if not c.fetchone():
                    messagebox.showerror("Error", "Current password is incorrect.")
                    conn.close()
                    return

                # Update record
                c.execute("UPDATE users SET username = %s, password = %s WHERE username = %s", 
                          (new_u, new_p, self.current_username))
                conn.commit()
                conn.close()
                
                self.current_username = new_u
                messagebox.showinfo("Success", "Account details updated successfully!")
                old_p_var.set("")
                new_p_var.set("")
            except Exception as e:
                messagebox.showerror("Database Error", str(e))

        ctk.CTkButton(card, text="Update Account", command=update_account, fg_color=SUCCESS, 
                      height=45, width=400, font=("Inter", 14, "bold")).pack(pady=40)
        ctk.CTkButton(card, text="Cancel", command=self.show_dashboard, fg_color="transparent", text_color=DANGER).pack()

    def init_db(self):
        """Initializes the MySQL database and tables."""
        try:
            # Connect to the database using the provided configuration
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()

            # Create users table first and seed admin immediately
            c.execute('''CREATE TABLE IF NOT EXISTS users (
                id INT AUTO_INCREMENT PRIMARY KEY, 
                username VARCHAR(255) UNIQUE, 
                password VARCHAR(255), 
                role VARCHAR(50))''')
            
            c.execute("INSERT IGNORE INTO users (username, password, role) VALUES ('Abhi', 'Abhi', 'admin')")
            conn.commit() # Save user immediately so login doesn't fail

            c.execute('''CREATE TABLE IF NOT EXISTS assets (id INT AUTO_INCREMENT PRIMARY KEY, category VARCHAR(50), name VARCHAR(255))''')
            c.execute('''CREATE TABLE IF NOT EXISTS teacher_expertise (id INT AUTO_INCREMENT PRIMARY KEY, teacher VARCHAR(255), subject VARCHAR(255))''')
            c.execute('''CREATE TABLE IF NOT EXISTS subject_rooms (id INT AUTO_INCREMENT PRIMARY KEY, subject VARCHAR(255), room VARCHAR(255))''')
            c.execute('''CREATE TABLE IF NOT EXISTS class_room_map (id INT AUTO_INCREMENT PRIMARY KEY, class VARCHAR(255), room VARCHAR(255))''')
            c.execute('''CREATE TABLE IF NOT EXISTS history (id INT AUTO_INCREMENT PRIMARY KEY, timestamp VARCHAR(50), filename VARCHAR(500))''')
            c.execute('''CREATE TABLE IF NOT EXISTS metadata (meta_key VARCHAR(100) PRIMARY KEY, meta_value LONGTEXT)''') # For generated_timetable
            c.execute('''CREATE TABLE IF NOT EXISTS deleted_assets (id INT AUTO_INCREMENT PRIMARY KEY, category VARCHAR(50), item_name VARCHAR(255), original_json_data LONGTEXT, deleted_at DATETIME)''')
            c.execute('''CREATE TABLE IF NOT EXISTS teacher_details (name VARCHAR(255) PRIMARY KEY, email VARCHAR(255), phone VARCHAR(50))''')
            c.execute('''CREATE TABLE IF NOT EXISTS ai_history (id INT AUTO_INCREMENT PRIMARY KEY, role VARCHAR(20), content LONGTEXT, timestamp DATETIME)''')
            c.execute('''CREATE TABLE IF NOT EXISTS teacher_feedback (id INT AUTO_INCREMENT PRIMARY KEY, teacher_name VARCHAR(255), reason TEXT, sentiment VARCHAR(20), timestamp DATETIME)''')
            c.execute('''CREATE TABLE IF NOT EXISTS teacher_preferences (teacher_name VARCHAR(255) PRIMARY KEY, preference_score FLOAT DEFAULT 1.0)''')
            c.execute('''CREATE TABLE IF NOT EXISTS manual_preferences (teacher_name VARCHAR(255) PRIMARY KEY, pref_text TEXT)''')
            c.execute('''CREATE TABLE IF NOT EXISTS exams (id INT AUTO_INCREMENT PRIMARY KEY, subject VARCHAR(255), class VARCHAR(255), exam_date DATE, slot VARCHAR(50), room VARCHAR(100), invigilator VARCHAR(255))''')
            
            # Migration: Ensure sentiment column exists for existing databases
            c.execute("SHOW COLUMNS FROM teacher_feedback LIKE 'sentiment'")
            if not c.fetchone():
                c.execute("ALTER TABLE teacher_feedback ADD COLUMN sentiment VARCHAR(20) AFTER reason")
            conn.commit()
            conn.close()
        except Exception as e:
                print("FULL ERROR:", e)
                messagebox.showerror(
                "Database Error",
                f"Could not connect to MySQL:\n{str(e)}"
            )

    def load_data(self):
        """Loads data from the MySQL database."""
        self.data = {
            "teachers": [], "subjects": [], "classes": [], "labs": [], 
            "classrooms": [], "lab_rooms": [], "teacher_expertise": {}, 
            "subject_rooms": {}, "generated_timetable": {}, "class_room_map": {}, "history": [],
            "teacher_details": {}, "manual_preferences": {}
        }
        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            
            # Load simple assets
            c.execute("SELECT category, name FROM assets")
            for cat, name in c.fetchall():
                if cat in self.data: self.data[cat].append(name)
                
            # Load Expertise
            c.execute("SELECT teacher, subject FROM teacher_expertise")
            for t, s in c.fetchall():
                if t not in self.data["teacher_expertise"]: self.data["teacher_expertise"][t] = []
                self.data["teacher_expertise"][t].append(s)
                
            # Load Room Maps
            c.execute("SELECT subject, room FROM subject_rooms")
            self.data["subject_rooms"] = {s: r for s, r in c.fetchall() if r}
            
            c.execute("SELECT class, room FROM class_room_map")
            self.data["class_room_map"] = dict(c.fetchall())
            
            # Load History
            c.execute("SELECT timestamp, filename FROM history")
            self.data["history"] = [{"timestamp": t, "filename": f} for t, f in c.fetchall()]
            
            # Load Timetable Blob
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='generated_timetable'")
            row = c.fetchone()
            if row: self.data["generated_timetable"] = json.loads(row[0])
            
            # Load Learning Preferences
            c.execute("SELECT teacher_name, preference_score FROM teacher_preferences")
            self.teacher_scores = {name: score for name, score in c.fetchall()}

            # Load Teacher Details
            c.execute("SELECT name, email, phone FROM teacher_details")
            self.data["teacher_details"] = {name: {"email": e, "phone": p} for name, e, p in c.fetchall()}
            
            c.execute("SELECT teacher_name, pref_text FROM manual_preferences")
            self.data["manual_preferences"] = dict(c.fetchall())
            
            self.generated_timetable = self.data["generated_timetable"]
            self.class_room_map = self.data["class_room_map"]
            self.history = self.data["history"]
            # self.deleted_assets is not loaded here, it's queried directly when needed
            conn.close()
        except Exception as e:
            print(f"Error loading data: {e}")

    def save_data(self):
        """Saves current state to MySQL database."""
        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            
            c.execute("DELETE FROM assets")
            for cat in ["teachers", "subjects", "classes", "labs", "classrooms", "lab_rooms"]:
                for item in self.data[cat]:
                    c.execute("INSERT INTO assets (category, name) VALUES (%s, %s)", (cat, item))
                    
            c.execute("DELETE FROM teacher_expertise")
            for t, subs in self.data["teacher_expertise"].items():
                for s in subs: c.execute("INSERT INTO teacher_expertise (teacher, subject) VALUES (%s, %s)", (t, s))
                
            c.execute("DELETE FROM subject_rooms")
            for s, r in self.data["subject_rooms"].items(): c.execute("INSERT INTO subject_rooms (subject, room) VALUES (%s, %s)", (s, r))
                
            c.execute("DELETE FROM class_room_map")
            for cl, r in self.class_room_map.items(): c.execute("INSERT INTO class_room_map (class, room) VALUES (%s, %s)", (cl, r))
            # Deleted assets are managed separately, not part of this save_data

            c.execute("DELETE FROM teacher_details")
            for name, info in self.data["teacher_details"].items():
                c.execute("INSERT INTO teacher_details (name, email, phone) VALUES (%s, %s, %s)", 
                          (name, info["email"], info["phone"]))
            
            sql = "INSERT INTO metadata (meta_key, meta_value) VALUES (%s, %s) ON DUPLICATE KEY UPDATE meta_value = VALUES(meta_value)"
            c.execute(sql, ('generated_timetable', json.dumps(self.generated_timetable)))
            conn.commit()

            # Save History
            c.execute("DELETE FROM history") # Clear existing history to re-insert current state
            for entry in self.history:
                c.execute("INSERT INTO history (timestamp, filename) VALUES (%s, %s)", (entry["timestamp"], entry["filename"]))
            conn.close()
        except Exception as e:
            messagebox.showerror("Save Error", f"Failed to save to MySQL: {str(e)}")

    def clear_main_frame(self):
        for widget in self.main_container.winfo_children():
            widget.destroy()

    def show_dashboard(self):
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        scroll_container = ctk.CTkScrollableFrame(content_frame, fg_color="transparent")
        scroll_container.pack(fill="both", expand=True)

        ctk.CTkLabel(scroll_container, text="🚀 Control Dashboard", 
                     font=ctk.CTkFont(size=36, weight="bold"), text_color=TEXT_MAIN).pack(pady=(10, 30))

        if self.generated_timetable:
            resume_btn = ctk.CTkButton(scroll_container, text="📄 View Previous Generated Record", command=self.show_results, 
                                       fg_color=SUCCESS, height=45, font=("Inter", 14, "bold"))
            resume_btn.pack(pady=(0, 20))

        stats_frame = ctk.CTkFrame(scroll_container, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER)
        stats_frame.pack(fill="x", padx=20, pady=10)
        stats_text = (f"👥 Teachers: {len(self.data['teachers'])} | 📚 Subjects: {len(self.data['subjects'])} | "
                      f"🏫 Classes: {len(self.data['classes'])} | 🏠 Classrooms: {len(self.data.get('classrooms',[]))} | "
                      f"🧪 Lab Rooms: {len(self.data.get('lab_rooms',[]))}")
        ctk.CTkLabel(stats_frame, text=stats_text, 
                     font=("Inter", 15, "bold"), text_color=TEXT_MAIN).pack(pady=20)

        btn_container = ctk.CTkFrame(scroll_container, fg_color="transparent")
        btn_container.pack(expand=True)
        
        buttons = [
            ("📊 Generate", self.show_generator),
            ("👨‍🏫 Teachers", lambda: self.show_manage("teachers")),
            ("📚 Subjects", lambda: self.show_manage("subjects")),
            ("🏫 Classes", lambda: self.show_manage("classes")),
            ("🧪 Labs", lambda: self.show_manage("labs")),
            ("🏠 Classrooms", lambda: self.show_manage("classrooms")),
            ("🔬 Lab Rooms", lambda: self.show_manage("lab_rooms")),
            (" Analytics", self.show_analytics)
        ]
        
        for i, (text, cmd) in enumerate(buttons):
            btn = ctk.CTkButton(btn_container, text=text, height=120, width=220, 
                                command=cmd, font=("Inter", 16, "bold"), corner_radius=15, border_width=1, 
                                border_color=ACCENT, fg_color=BG_CARD, hover_color=ACCENT, text_color=TEXT_MAIN)
            btn.grid(row=i//2, column=i%2, padx=20, pady=20)
            btn.configure(state="disabled")
            self.after(100 * (i+1), lambda b=btn: b.configure(state="normal"))
            
        ctk.CTkButton(scroll_container, text="⚠️ Reset All Data", command=self.reset_all_data, 
                     fg_color="transparent", text_color=DANGER, font=("Inter", 12)).pack(side="bottom", pady=20)

    def show_exam_management(self):
        """Robust Exam Management Hub with Selection, Generation, and List View."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        header = ctk.CTkFrame(content_frame, fg_color="transparent")
        header.pack(fill="x", pady=(10, 15))
        ctk.CTkLabel(header, text="📝 Exam Management Hub", font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(side="left", padx=20)
        ctk.CTkButton(header, text="🏠 Dashboard", command=self.show_dashboard, width=120, fg_color=ACCENT).pack(side="right", padx=20)

        scroll = ctk.CTkScrollableFrame(content_frame, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER)
        scroll.pack(fill="both", expand=True, padx=20, pady=10)

        # 1. Quick Actions
        actions = ctk.CTkFrame(scroll, fg_color=CARD_INNER, corner_radius=15)
        actions.pack(fill="x", padx=10, pady=10)
        ctk.CTkButton(actions, text="📄 Export PDF", command=self.export_exam_duty_chart, fg_color="#8B5CF6", width=140).pack(side="left", padx=10, pady=10)
        ctk.CTkButton(actions, text="📊 Export Excel", command=self.export_exam_excel, fg_color=SUCCESS, width=140).pack(side="left", padx=10, pady=10)

        # 2. Scheduling Form
        form = ctk.CTkFrame(scroll, fg_color=CARD_INNER, corner_radius=15, border_width=1, border_color=BORDER)
        form.pack(fill="x", padx=10, pady=10)
        
        ctk.CTkLabel(form, text="Schedule New Batch", font=("Inter", 18, "bold"), text_color=ACCENT).pack(pady=10)
        
        grid = ctk.CTkFrame(form, fg_color="transparent")
        grid.pack(fill="x", padx=20, pady=10)
        grid.columnconfigure((0, 1, 2), weight=1)

        # Subjects
        sub_frame = ctk.CTkFrame(grid, fg_color="transparent")
        sub_frame.grid(row=0, column=0, sticky="nsew", padx=5)
        ctk.CTkLabel(sub_frame, text="Select Subjects:", font=("Inter", 12, "bold")).pack(anchor="w")
        sub_scroll = ctk.CTkScrollableFrame(sub_frame, height=120)
        sub_scroll.pack(fill="both", expand=True, pady=5)
        sub_checks = []
        for s in sorted(self.data["subjects"] + self.data["labs"]):
            v = ctk.BooleanVar(); ctk.CTkCheckBox(sub_scroll, text=s, variable=v).pack(anchor="w", pady=1)
            sub_checks.append((s, v))

        # Classes
        cls_frame = ctk.CTkFrame(grid, fg_color="transparent")
        cls_frame.grid(row=0, column=1, sticky="nsew", padx=5)
        ctk.CTkLabel(cls_frame, text="Select Classes:", font=("Inter", 12, "bold")).pack(anchor="w")
        cls_scroll = ctk.CTkScrollableFrame(cls_frame, height=120)
        cls_scroll.pack(fill="both", expand=True, pady=5)
        cls_checks = []
        for c in sorted(self.data["classes"]):
            v = ctk.BooleanVar(); ctk.CTkCheckBox(cls_scroll, text=c, variable=v).pack(anchor="w", pady=1)
            cls_checks.append((c, v))

        # Settings
        set_frame = ctk.CTkFrame(grid, fg_color="transparent")
        set_frame.grid(row=0, column=2, sticky="nsew", padx=5)
        date_var = ctk.StringVar(value=datetime.now().strftime("%Y-%m-%d"))
        slot_var = ctk.StringVar(value="Morning (09:00-12:00)")
        ctk.CTkLabel(set_frame, text="Exam Date:").pack(anchor="w")
        ctk.CTkEntry(set_frame, textvariable=date_var, width=150).pack(pady=5)
        ctk.CTkLabel(set_frame, text="Slot:").pack(anchor="w")
        ctk.CTkOptionMenu(set_frame, variable=slot_var, values=["Morning (09:00-12:00)", "Afternoon (13:00-16:00)"], width=150).pack(pady=5)

        def generate():
            subs = [s for s, v in sub_checks if v.get()]
            clss = [c for c, v in cls_checks if v.get()]
            if not subs or not clss:
                messagebox.showwarning("Input Missing", "Please select at least one subject and one class.")
                return
            
            try:
                rooms = self.data["classrooms"] + self.data["lab_rooms"]
                if not rooms: messagebox.showerror("Error", "Add rooms first!"); return
                
                conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
                for idx, cls in enumerate(clss):
                    for sub in subs:
                        c.execute("SELECT invigilator FROM exams WHERE exam_date = %s AND slot = %s", (date_var.get(), slot_var.get()))
                        busy = [r[0] for r in c.fetchall()]
                        avail = [t for t in self.data["teachers"] if t not in busy]
                        inv = random.choice(avail) if avail else "TBD"
                        rm = rooms[idx % len(rooms)]
                        c.execute("INSERT INTO exams (subject, class, exam_date, slot, room, invigilator) VALUES (%s, %s, %s, %s, %s, %s)",
                                  (sub, cls, date_var.get(), slot_var.get(), rm, inv))
                conn.commit(); conn.close()
                self.show_exam_management()
                messagebox.showinfo("Success", "Schedule Generated!")
            except Exception as e: messagebox.showerror("DB Error", str(e))

        ctk.CTkButton(form, text="🚀 Generate Schedule", command=generate, fg_color=ACCENT, height=40).pack(pady=10)

        # 3. Existing Records
        ctk.CTkLabel(scroll, text="📅 Existing Exam Schedule", font=("Inter", 18, "bold"), text_color=ACCENT).pack(pady=10)
        
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT id, subject, class, exam_date, slot, room, invigilator FROM exams ORDER BY exam_date ASC")
            rows = c.fetchall(); conn.close()
            
            if not rows:
                ctk.CTkLabel(scroll, text="No exams scheduled yet.", font=("Inter", 14, "italic")).pack(pady=20)
            
            for eid, sub, cls, dt, slt, rm, inv in rows:
                item = ctk.CTkFrame(scroll, fg_color=CARD_INNER, border_width=1, border_color=BORDER)
                item.pack(fill="x", pady=3, padx=10)
                txt = f"📅 {dt} | {slt} | 📘 {sub} ({cls}) | 🏠 {rm} | 👨‍🏫 {inv}"
                ctk.CTkLabel(item, text=txt, font=("Inter", 12)).pack(side="left", padx=15, pady=10)
                ctk.CTkButton(item, text="🗑️", width=40, fg_color=DANGER, command=lambda i=eid: self.delete_exam(i)).pack(side="right", padx=10)
        except Exception as e:
            print(f"Error loading exams: {e}")

    def export_exam_excel(self):
        """Exports the exam schedule to an Excel file."""
        if pd is None:
            messagebox.showerror("Error", "Pandas library not found."); return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", filetypes=[("Excel", "*.xlsx")])
        if not path: return
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT exam_date, slot, class, subject, room, invigilator FROM exams ORDER BY exam_date ASC")
            data = c.fetchall(); conn.close()
            df = pd.DataFrame(data, columns=["Date", "Slot", "Class", "Subject", "Room", "Invigilator"])
            df.to_excel(path, index=False)
            messagebox.showinfo("Success", "Excel exported!")
        except Exception as e: messagebox.showerror("Error", str(e))

    def show_whatsapp_hub(self):
        """Standalone Hub for WhatsApp Settings and Notifications."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="📱 WhatsApp Communications", font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(pady=20)
        
        card = ctk.CTkFrame(content_frame, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER, width=600, height=400)
        card.pack(pady=20); card.pack_propagate(False)

        ctk.CTkButton(card, text="⚙️ Configure Twilio API Keys", command=self.show_whatsapp_settings, fg_color=ACCENT, height=50, width=400).pack(pady=30)
        ctk.CTkButton(card, text="📢 Notify All Invigilators via WhatsApp", command=self.notify_exam_invigilators, fg_color=SUCCESS, height=50, width=400).pack(pady=10)
        ctk.CTkLabel(card, text="Note: Make sure teachers have phone numbers set in 'Teacher Details'.", font=("Inter", 11), text_color=TEXT_PALE).pack(pady=20)

    def delete_exam(self, eid):
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("DELETE FROM exams WHERE id = %s", (eid,))
            conn.commit(); conn.close(); self.show_exam_management()
        except Exception as e: messagebox.showerror("Error", str(e))

    def show_whatsapp_settings(self):
        """UI for Twilio API setup."""
        dialog = ctk.CTkToplevel(self); dialog.title("WhatsApp Configuration"); dialog.geometry("450x450"); dialog.after(10, dialog.lift)
        ctk.CTkLabel(dialog, text="💬 WhatsApp (Twilio) Setup", font=("Inter", 20, "bold")).pack(pady=20)
        
        sid_v = ctk.StringVar(); tok_v = ctk.StringVar(); ph_v = ctk.StringVar()
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='twilio_sid'"); r = c.fetchone(); sid_v.set(r[0] if r else "")
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='twilio_tok'"); r = c.fetchone(); tok_v.set(r[0] if r else "")
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='twilio_ph'"); r = c.fetchone(); ph_v.set(r[0] if r else "")
            conn.close()
        except: pass

        ctk.CTkLabel(dialog, text="Twilio Account SID:").pack(padx=40, anchor="w")
        ctk.CTkEntry(dialog, textvariable=sid_v, width=350).pack(pady=5)
        ctk.CTkLabel(dialog, text="Twilio Auth Token:").pack(padx=40, anchor="w", pady=5)
        ctk.CTkEntry(dialog, textvariable=tok_v, width=350, show="*").pack(pady=5)
        ctk.CTkLabel(dialog, text="Twilio WhatsApp Number (whatsapp:+1...):").pack(padx=40, anchor="w", pady=5)
        ctk.CTkEntry(dialog, textvariable=ph_v, width=350, placeholder_text="whatsapp:+14155238886").pack(pady=5)

        def save():
            try:
                conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
                sql = "INSERT INTO metadata (meta_key, meta_value) VALUES (%s, %s) ON DUPLICATE KEY UPDATE meta_value = VALUES(meta_value)"
                c.execute(sql, ("twilio_sid", sid_v.get().strip()))
                c.execute(sql, ("twilio_tok", tok_v.get().strip()))
                c.execute(sql, ("twilio_ph", ph_v.get().strip()))
                conn.commit(); conn.close(); messagebox.showinfo("Success", "WhatsApp Settings Saved!"); dialog.destroy()
            except Exception as e: messagebox.showerror("Error", str(e))
        ctk.CTkButton(dialog, text="💾 Save API Keys", command=save, fg_color=SUCCESS).pack(pady=30)

    def send_whatsapp_notification(self, teacher_name, message_text):
        """Sends a WhatsApp message via Twilio API."""
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='twilio_sid'"); r1 = c.fetchone(); sid = r1[0] if r1 else None
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='twilio_tok'"); r2 = c.fetchone(); tok = r2[0] if r2 else None
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='twilio_ph'"); r3 = c.fetchone(); from_ph = r3[0] if r3 else None
            conn.close()

            if not sid or not tok or not from_ph: return False

            teacher_ph = self.data["teacher_details"].get(teacher_name, {}).get("phone")
            if not teacher_ph: return False
            
            # Ensure 'From' and 'To' have whatsapp: prefix
            f_ph = from_ph.strip()
            if not f_ph.startswith("whatsapp:"): f_ph = f"whatsapp:{f_ph}"
            
            t_ph = "".join(filter(str.isdigit, teacher_ph.strip()))
            if len(t_ph) == 10: t_ph = "91" + t_ph
            if not t_ph.startswith("+"): t_ph = "+" + t_ph
            to_ph = f"whatsapp:{t_ph}"
            
            url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
            data = {"From": f_ph, "To": to_ph, "Body": message_text}
            response = requests.post(url, data=data, auth=(sid, tok))
            
            if response.status_code == 201: print("accept")
            return response.status_code == 201
        except: return False

    def notify_exam_invigilators(self):
        """Batch notify all invigilators via WhatsApp."""
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT subject, class, exam_date, slot, invigilator FROM exams")
            exams = c.fetchall(); conn.close()
            success_count = 0
            for sub, cls, dt, slt, inv in exams:
                msg = f"Hello {inv}, you have Invigilation Duty: \nExam: {sub} ({cls})\nDate: {dt}\nSlot: {slt}. \n- Scheduler Pro"
                if self.send_whatsapp_notification(inv, msg): success_count += 1
            
            messagebox.showinfo("WhatsApp Sync", f"Sent {success_count} notifications to invigilators!")
        except Exception as e: messagebox.showerror("Error", str(e))

    def send_whatsapp_timetables_to_teachers(self):
        """Opens a selection dialog to choose multiple teachers for WhatsApping their schedules."""
        if not self.generated_timetable: 
            return messagebox.showwarning("Warning", "Generate a timetable first!")

        teachers_with_phone = [t for t in self.data["teachers"] if self.data["teacher_details"].get(t, {}).get("phone")]

        if not teachers_with_phone:
            return messagebox.showinfo("Info", "No teachers have phone numbers configured in 'Teacher Details'.")

        dialog = ctk.CTkToplevel(self); dialog.title("WhatsApp Recipients"); dialog.geometry("450x550"); dialog.after(10, dialog.lift)
        ctk.CTkLabel(dialog, text="📱 WhatsApp Schedule Delivery", font=("Inter", 18, "bold")).pack(pady=20)
        
        scroll = ctk.CTkScrollableFrame(dialog, height=350); scroll.pack(fill="x", padx=20, pady=5)
        selection_vars = {}
        for t in sorted(teachers_with_phone):
            var = ctk.BooleanVar(value=True) 
            chk = ctk.CTkCheckBox(scroll, text=f"{t} ({self.data['teacher_details'][t]['phone']})", variable=var)
            chk.pack(anchor="w", padx=10, pady=5); selection_vars[t] = var

        def start_sending():
            selected = [t for t, v in selection_vars.items() if v.get()]
            if not selected: messagebox.showwarning("Warning", "Please select at least one teacher."); return
            dialog.destroy(); self.execute_whatsapp_timetable_sending(selected)

        ctk.CTkButton(dialog, text="🚀 Send via WhatsApp", command=start_sending, fg_color="#25D366", height=45).pack(pady=20)

    def execute_whatsapp_timetable_sending(self, target_teachers):
        """Formulates and sends the weekly schedule to chosen teachers via Twilio WhatsApp."""
        def run_task():
            success, fail = 0, 0
            for t_name in target_teachers:
                msg = f"*Weekly Teaching Schedule for {t_name}*\n\n"
                found = False
                for day, classes in self.generated_timetable.items():
                    entries = []
                    for cls, periods in classes.items():
                        for p in periods:
                            if p["teacher"] == t_name:
                                entries.append(f"⏰ {p['time']}: {p['subject']} ({cls}) [Room: {p.get('room','N/A')}]")
                    
                    if entries:
                        found = True
                        msg += f"*{day.upper()}:*\n" + "\n".join(entries) + "\n\n"
                
                if not found: continue
                msg += "_Generated by Scheduler Pro System_"
                if self.send_whatsapp_notification(t_name, msg): success += 1
                else: fail += 1
            self.after(0, lambda: messagebox.showinfo("WA Status", f"WhatsApp Delivery Complete!\nSuccess: {success}\nFailed: {fail}"))

        threading.Thread(target=run_task, daemon=True).start()

    def reset_all_data(self):
        if messagebox.askyesno("Critical", "Are you sure? This will delete all Teachers, Subjects, Classes, and History!"):
            self.data = {"teachers": [], "subjects": [], "classes": [], "labs": [], "classrooms": [], "lab_rooms": [], 
                         "generated_timetable": {}, "history": [], "teacher_expertise": {}, "subject_rooms": {}}
            self.save_data(); self.load_data(); self.show_dashboard()

    def bulk_import(self, category):
        """Import multiple assets from a text file (one per line)."""
        path = filedialog.askopenfilename(filetypes=[("Text files", "*.txt"), ("CSV files", "*.csv")])
        if not path: return
        try:
            with open(path, 'r') as f:
                new_items = [line.strip() for line in f if line.strip()]
            added = 0
            for item in new_items:
                if item not in self.data[category]:
                    self.data[category].append(item)
                    added += 1
            self.save_data()
            self.show_manage(self.current_manage_filter)
            messagebox.showinfo("Import Success", f"Added {added} new items to {category}.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to import: {str(e)}")

    def show_manage(self, category_filter=None):
        self.current_manage_filter = category_filter
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        header_text = f"🛠️ {category_filter.replace('_', ' ').capitalize()} Management" if category_filter else "🛠️ Asset Management"
        ctk.CTkLabel(content_frame, text=header_text, font=ctk.CTkFont(size=32, weight="bold"), 
                     text_color=TEXT_MAIN).pack(pady=(10, 20))

        # Back Button to Dashboard
        ctk.CTkButton(content_frame, text="⬅ Back to Dashboard", command=self.show_dashboard, 
                      fg_color="transparent", text_color=ACCENT, font=("Inter", 13, "bold"), 
                      hover_color=BG_CARD, width=160).pack(pady=(0, 10))

        main_scroll = ctk.CTkScrollableFrame(content_frame, fg_color="transparent")
        main_scroll.pack(fill="both", expand=True, padx=20)

        categories = [category_filter] if category_filter else ["teachers", "subjects", "classes", "labs", "classrooms", "lab_rooms"]
        for category in categories:
            section_card = ctk.CTkFrame(main_scroll, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER)
            section_card.pack(fill="x", pady=15, padx=10)
            ctk.CTkLabel(section_card, text=f"Manage {category.replace('_',' ').capitalize()}", font=("Inter", 20, "bold"), text_color=ACCENT).pack(pady=(15, 10), padx=20, anchor="w")

            input_frame = ctk.CTkFrame(section_card, fg_color="transparent")
            input_frame.pack(fill="x", padx=20, pady=5)
            val_var = ctk.StringVar()
            entry = ctk.CTkEntry(input_frame, textvariable=val_var, placeholder_text=f"Add {category[:-1]}...", height=45, corner_radius=10)
            entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

            def add_item_callback(cat=category, sv=val_var):
                val = sv.get().strip()
                if val and val not in self.data[cat]:
                    self.data[cat].append(val)
                    self.save_data()
                    self.show_manage(self.current_manage_filter)
                elif val: messagebox.showwarning("Error", "Item already exists!")

            # Bind the Enter key to the input field
            entry.bind("<Return>", lambda event, cb=add_item_callback: cb())

            ctk.CTkButton(input_frame, text="Add", width=60, height=45, command=add_item_callback, font=("Arial", 12, "bold")).pack(side="left", padx=2)
            ctk.CTkButton(input_frame, text="📥 Bulk", width=60, height=45, command=lambda c=category: self.bulk_import(c), font=("Arial", 12, "bold"), fg_color="#475569").pack(side="left", padx=2)

            list_frame = ctk.CTkFrame(section_card, fg_color="transparent")
            list_frame.pack(fill="both", expand=True, padx=20, pady=(10, 20))
            val_var.trace_add("write", lambda *args, cat=category, sv=val_var, f=list_frame: self.refresh_manage_list(cat, sv.get(), f))
            self.refresh_manage_list(category, "", list_frame)

    def refresh_manage_list(self, category, query, frame):
        for widget in frame.winfo_children(): widget.destroy()
        items = [i for i in self.data[category] if query.lower() in i.lower()]
        if not items:
            ctk.CTkLabel(frame, text="No items found...", font=("Arial", 12, "italic"), text_color="gray").pack(pady=5)
            return
        for item in items:
            row = ctk.CTkFrame(frame, fg_color=CARD_INNER, corner_radius=12, border_width=1, border_color=BORDER)
            row.pack(fill="x", pady=4)
            ctk.CTkLabel(row, text=f"• {item}", font=("Inter", 15), text_color=TEXT_MAIN).pack(side="left", padx=20, pady=10)

            # Delete Button
            ctk.CTkButton(row, text="🗑️", width=35, height=30, fg_color="transparent", text_color=DANGER,
                          hover_color="#450a0a", command=lambda c=category, i=item: self.delete_item(c, i)).pack(side="right", padx=10)

            # Edit Button
            ctk.CTkButton(row, text="✏️", width=35, height=30, fg_color="transparent", text_color=ACCENT,
                          command=lambda c=category, i=item: self.edit_item(c, i)).pack(side="right", padx=5)

            if category == "teachers":
                ctk.CTkButton(row, text="🎓 Expert", width=60, height=30, fg_color="#334155", 
                              command=lambda t=item: self.show_expertise_dialog(t)).pack(side="right", padx=2)
            
            if category == "classes":
                ctk.CTkButton(row, text="🏠 Room", width=60, height=30, fg_color="#334155", 
                              command=lambda c=item: self.show_class_room_dialog(c)).pack(side="right", padx=2)
            
            if category in ["subjects", "labs"]:
                is_lab = (category == "labs")
                ctk.CTkButton(row, text="🏠 Room", width=60, height=30, fg_color="#334155", 
                              command=lambda s=item, il=is_lab: self.show_room_link_dialog(s, il)).pack(side="right", padx=2)

    def edit_item(self, category, old_item):
        """Opens a dialog to rename an existing asset and updates all references."""
        dialog = ctk.CTkToplevel(self)
        dialog.title(f"Edit {category[:-1].capitalize()}")
        dialog.geometry("400x220")
        dialog.after(10, dialog.lift)
        
        ctk.CTkLabel(dialog, text=f"Rename '{old_item}' to:", font=("Inter", 14)).pack(pady=20)
        new_val_var = ctk.StringVar(value=old_item)
        entry = ctk.CTkEntry(dialog, textvariable=new_val_var, width=280, height=40)
        entry.pack(pady=10)
        entry.focus()

        def save_rename(event=None):
            new_item = new_val_var.get().strip()
            if not new_item or new_item == old_item:
                dialog.destroy(); return
            
            if new_item in self.data[category]:
                messagebox.showerror("Error", "This name already exists!")
                return

            # 1. Update main list
            idx = self.data[category].index(old_item)
            self.data[category][idx] = new_item

            # 2. Update Expertise references
            if category == "teachers":
                if old_item in self.data.get("teacher_expertise", {}):
                    self.data["teacher_expertise"][new_item] = self.data["teacher_expertise"].pop(old_item)
            
            elif category in ["subjects", "labs"]:
                # Update linked rooms
                if old_item in self.data.get("subject_rooms", {}):
                    self.data["subject_rooms"][new_item] = self.data["subject_rooms"].pop(old_item)
                # Update expertise lists in all teachers
                for t in self.data.get("teacher_expertise", {}):
                    if old_item in self.data["teacher_expertise"][t]:
                        s_idx = self.data["teacher_expertise"][t].index(old_item)
                        self.data["teacher_expertise"][t][s_idx] = new_item
            
            elif category in ["classrooms", "lab_rooms"]:
                # Update subject-to-room links
                for s, r in self.data.get("subject_rooms", {}).items():
                    if r == old_item: self.data["subject_rooms"][s] = new_item
                # Update class-to-room default map
                for c, r in self.data.get("class_room_map", {}).items():
                    if r == old_item: self.data["class_room_map"][c] = new_item

            elif category == "classes":
                if old_item in self.data.get("class_room_map", {}):
                    self.data["class_room_map"][new_item] = self.data["class_room_map"].pop(old_item)

            self.save_data()
            dialog.destroy()
            self.show_manage(self.current_manage_filter)

        entry.bind("<Return>", save_rename)
        ctk.CTkButton(dialog, text="Save Changes", command=save_rename, fg_color=SUCCESS, height=40).pack(pady=10)

    def show_expertise_dialog(self, teacher):
        """Dialog to select which subjects a teacher can teach."""
        dialog = ctk.CTkToplevel(self); dialog.title(f"Expertise: {teacher}"); dialog.geometry("400x500"); dialog.after(10, dialog.lift)
        scroll = ctk.CTkScrollableFrame(dialog); scroll.pack(fill="both", expand=True, padx=10, pady=10)
        
        current_expertise = self.data.get("teacher_expertise", {}).get(teacher, [])
        checks = {}
        for sub in (self.data["subjects"] + self.data["labs"]):
            var = ctk.BooleanVar(value=sub in current_expertise)
            ctk.CTkCheckBox(scroll, text=sub, variable=var).pack(anchor="w", pady=5)
            checks[sub] = var
            
        def save():
            self.data["teacher_expertise"][teacher] = [s for s, v in checks.items() if v.get()]
            self.save_data(); dialog.destroy()
        ctk.CTkButton(dialog, text="Save Expertise", command=save, fg_color=ACCENT).pack(pady=10)

    def show_room_link_dialog(self, subject, is_lab_subject):
        """Dialog to fix a specific room for a subject/lab."""
        dialog = ctk.CTkToplevel(self); dialog.title(f"Fix Room: {subject}"); dialog.geometry("350x250"); dialog.after(10, dialog.lift)
        ctk.CTkLabel(dialog, text=f"Select fixed room for {subject}", font=("Inter", 14)).pack(pady=20)
        
        # Determine available rooms based on whether it's a lab subject or theory subject
        if is_lab_subject:
            available_rooms = self.data.get("lab_rooms", [])
        else:
            available_rooms = self.data.get("classrooms", [])

        rooms_options = ["None (Use Default)"] + available_rooms
        current_linked_room = self.data.get("subject_rooms", {}).get(subject, "None (Use Default)")
        
        # Ensure the current_linked_room is still valid, otherwise default
        if current_linked_room not in available_rooms and current_linked_room != "None (Use Default)":
            current_linked_room = "None (Use Default)"

        room_var = ctk.StringVar(value=current_linked_room)
        ctk.CTkOptionMenu(dialog, values=rooms_options, variable=room_var, width=200).pack(pady=10)
        
        def save():
            val = room_var.get(); self.data["subject_rooms"][subject] = val if val != "None (Use Default)" else None
            self.save_data(); dialog.destroy()
        ctk.CTkButton(dialog, text="Link Room", command=save, fg_color=ACCENT).pack(pady=20)

    def show_class_room_dialog(self, class_name):
        """Dialog to fix a specific classroom for a class."""
        dialog = ctk.CTkToplevel(self); dialog.title(f"Fix Room: {class_name}"); dialog.geometry("350x250"); dialog.after(10, dialog.lift)
        ctk.CTkLabel(dialog, text=f"Select fixed classroom for {class_name}", font=("Inter", 14)).pack(pady=20)
        
        rooms = ["None (Auto-assign)"] + self.data.get("classrooms", [])
        current = self.class_room_map.get(class_name, "None (Auto-assign)")
        room_var = ctk.StringVar(value=current)
        ctk.CTkOptionMenu(dialog, values=rooms, variable=room_var, width=200).pack(pady=10)
        
        def save():
            val = room_var.get()
            if val == "None (Auto-assign)": self.class_room_map.pop(class_name, None)
            else: self.class_room_map[class_name] = val
            self.save_data(); dialog.destroy()
        ctk.CTkButton(dialog, text="Link Room", command=save, fg_color=ACCENT).pack(pady=20)

    def delete_item(self, category, item):
        if not messagebox.askyesno("Confirm", f"Are you sure you want to delete '{item}'? It will be moved to Recycle Bin."):
            return

        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()

            # 1. Capture original data for potential restore
            original_data = {"name": item, "category": category}
            if category == "teachers":
                original_data["expertise"] = self.data["teacher_expertise"].get(item, [])
            elif category in ["subjects", "labs"]:
                original_data["room_link"] = self.data["subject_rooms"].get(item, None)
                original_data["teachers_with_expertise"] = [t for t, subs in self.data["teacher_expertise"].items() if item in subs]
            elif category == "classes":
                original_data["class_room_map_entry"] = self.class_room_map.get(item, None)
            elif category in ["classrooms", "lab_rooms"]:
                original_data["linked_subjects"] = [s for s, r in self.data["subject_rooms"].items() if r == item]
                original_data["linked_classes"] = [c for c, r in self.class_room_map.items() if r == item]
            
            # Insert into deleted_assets table
            c.execute("INSERT INTO deleted_assets (category, item_name, original_json_data, deleted_at) VALUES (%s, %s, %s, NOW())",
                      (category, item, json.dumps(original_data)))
            conn.commit()

            # 2. Perform the actual deletion from active data
            self.data[category].remove(item)
            if category == "teachers":
                self.data["teacher_expertise"].pop(item, None)
            elif category in ["subjects", "labs"]:
                self.data["subject_rooms"].pop(item, None)
                for t in self.data["teacher_expertise"]:
                    if item in self.data["teacher_expertise"][t]: self.data["teacher_expertise"][t].remove(item)
            elif category == "classes":
                self.class_room_map.pop(item, None)
            elif category in ["classrooms", "lab_rooms"]:
                for s, r in list(self.data["subject_rooms"].items()):
                    if r == item: self.data["subject_rooms"].pop(s)
                for cl, r in list(self.class_room_map.items()):
                    if r == item: self.class_room_map.pop(cl)
            
            self.save_data() # Save active data changes
            conn.close()
            self.show_manage(self.current_manage_filter)
            messagebox.showinfo("Success", f"'{item}' moved to Recycle Bin.")
        except Exception as e:
            messagebox.showerror("Error", f"Failed to delete item: {str(e)}")
            if 'conn' in locals() and conn.is_connected(): conn.close()

    def show_recycle_bin(self):
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="🗑️ Recycle Bin", font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(pady=20)
        ctk.CTkButton(content_frame, text="⬅ Back to Dashboard", command=self.show_dashboard, 
                      fg_color="transparent", text_color=ACCENT, font=("Inter", 13, "bold"), 
                      hover_color=BG_CARD, width=160).pack(pady=(0, 10))

        scroll = ctk.CTkScrollableFrame(content_frame, fg_color=BG_CARD, corner_radius=20, border_color=BORDER, border_width=1)
        scroll.pack(fill="both", expand=True, padx=40, pady=20)

        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            c.execute("SELECT id, category, item_name, deleted_at FROM deleted_assets ORDER BY deleted_at DESC")
            deleted_items = c.fetchall()
            conn.close()

            if not deleted_items:
                ctk.CTkLabel(scroll, text="Recycle Bin is empty.", font=("Inter", 16), text_color=TEXT_PALE).pack(pady=20)
                return

            for item_id, category, item_name, deleted_at in deleted_items:
                row = ctk.CTkFrame(scroll, fg_color=CARD_INNER, corner_radius=12, border_width=1, border_color=BORDER)
                row.pack(fill="x", pady=4, padx=10)
                
                info = f"🗑️ {item_name} ({category.capitalize()}) - Deleted: {deleted_at.strftime('%Y-%m-%d %H:%M')}"
                ctk.CTkLabel(row, text=info, font=("Inter", 14), text_color=TEXT_MAIN).pack(side="left", padx=20, pady=10)

                ctk.CTkButton(row, text="❌ Permanently Delete", width=120, height=30, fg_color=DANGER,
                              command=lambda id=item_id: self.permanent_delete_item(id)).pack(side="right", padx=10)
                ctk.CTkButton(row, text="↩️ Restore", width=80, height=30, fg_color=SUCCESS,
                              command=lambda id=item_id: self.restore_item(id)).pack(side="right", padx=5)
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load Recycle Bin: {str(e)}")
            if 'conn' in locals() and conn.is_connected(): conn.close()

    def restore_item(self, item_id):
        if not messagebox.askyesno("Confirm", "Are you sure you want to restore this item?"):
            return
        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            c.execute("SELECT category, original_json_data FROM deleted_assets WHERE id = %s", (item_id,))
            result = c.fetchone()
            if result:
                category, original_json_data = result
                original_data = json.loads(original_json_data)
                item_name = original_data["name"]

                # Restore to active data
                if category in ["teachers", "subjects", "classes", "labs", "classrooms", "lab_rooms"]:
                    if item_name not in self.data[category]: # Prevent duplicates if already exists
                        self.data[category].append(item_name)
                    
                    if category == "teachers":
                        if "expertise" in original_data:
                            self.data["teacher_expertise"][item_name] = original_data["expertise"]
                    elif category in ["subjects", "labs"]:
                        if "room_link" in original_data and original_data["room_link"] is not None:
                            self.data["subject_rooms"][item_name] = original_data["room_link"]
                        if "teachers_with_expertise" in original_data:
                            for t in original_data["teachers_with_expertise"]:
                                if t in self.data["teacher_expertise"] and item_name not in self.data["teacher_expertise"][t]:
                                    self.data["teacher_expertise"][t].append(item_name)
                    elif category == "classes":
                        if "class_room_map_entry" in original_data and original_data["class_room_map_entry"] is not None:
                            self.class_room_map[item_name] = original_data["class_room_map_entry"]
                    elif category in ["classrooms", "lab_rooms"]:
                        if "linked_subjects" in original_data:
                            for s in original_data["linked_subjects"]:
                                self.data["subject_rooms"][s] = item_name
                        if "linked_classes" in original_data:
                            for cl in original_data["linked_classes"]:
                                self.class_room_map[cl] = item_name
                elif category == "teacher_details": # Correctly placed elif for teacher_details
                    self.data["teacher_details"][item_name] = {"email": original_data.get("email"), "phone": original_data.get("phone")}
                
                # Delete from deleted_assets
                c.execute("DELETE FROM deleted_assets WHERE id = %s", (item_id,))
                conn.commit()
                self.save_data() # Save active data changes
                messagebox.showinfo("Success", f"'{item_name}' restored successfully.")
            else:
                messagebox.showwarning("Not Found", "Item not found in Recycle Bin.")
            conn.close()
            self.show_recycle_bin() # Refresh Recycle Bin view
        except Exception as e:
            messagebox.showerror("Error", f"Failed to restore item: {str(e)}")
            if 'conn' in locals() and conn.is_connected(): conn.close()

    def permanent_delete_item(self, item_id):
        if not messagebox.askyesno("Confirm", "Are you sure you want to permanently delete this item? This action cannot be undone."):
            return
        try:
            conn = mysql.connector.connect(**self.db_config)
            
            # Get item_name first, ensuring the cursor is properly handled
            item_name = "Item" # Default value
            with conn.cursor() as c_select:
                c_select.execute("SELECT item_name FROM deleted_assets WHERE id = %s", (item_id,))
                result = c_select.fetchone()
                if result:
                    item_name = result[0]
            
            # Now perform the delete operation with a new cursor context
            with conn.cursor() as c_delete:
                c_delete.execute("DELETE FROM deleted_assets WHERE id = %s", (item_id,))
                conn.commit()
            
            conn.close()
            messagebox.showinfo("Success", f"'{item_name}' permanently deleted.")
            self.show_recycle_bin() # Refresh Recycle Bin view
        except Exception as e:
            messagebox.showerror("Error", f"Failed to permanently delete item: {str(e)}")
            if 'conn' in locals() and conn.is_connected(): conn.close()

    def show_generator(self):
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)
        scroll = ctk.CTkScrollableFrame(content_frame)
        scroll.pack(fill="both", expand=True)

        ctk.CTkLabel(scroll, text="⚙️ Generator Settings", font=("Inter", 28, "bold")).pack(pady=20)
        
        ctk.CTkButton(scroll, text="⬅ Back to Dashboard", command=self.show_dashboard, 
                      fg_color="transparent", text_color=ACCENT, font=("Inter", 13, "bold"), 
                      hover_color=BG_CARD, width=160).pack(pady=(0, 10))

        form = ctk.CTkFrame(scroll, fg_color=BG_CARD, corner_radius=25, border_width=1, border_color=BORDER)
        form.pack(pady=10)
        form.grid_columnconfigure((0, 1, 2, 3), weight=1)

        ctk.CTkLabel(form, text="🕒 Start Time", font=("Inter", 12)).grid(row=0, column=0, padx=(20, 5), pady=15, sticky="e")
        self.start_time = ctk.CTkEntry(form, width=120); self.start_time.grid(row=0, column=1, padx=(5, 10), pady=15, sticky="w"); self.start_time.insert(0, "08:30")
        ctk.CTkLabel(form, text="⏲️ Duration (m)", font=("Inter", 12)).grid(row=0, column=2, padx=(10, 5), pady=15, sticky="e")
        self.period_min = ctk.CTkEntry(form, width=120); self.period_min.grid(row=0, column=3, padx=(5, 20), pady=15, sticky="w"); self.period_min.insert(0, "50")

        ctk.CTkLabel(form, text="🔢 Total Periods", font=("Inter", 12)).grid(row=1, column=0, padx=(20, 5), pady=15, sticky="e")
        self.num_periods = ctk.CTkEntry(form, width=120); self.num_periods.grid(row=1, column=1, padx=(5, 10), pady=15, sticky="w"); self.num_periods.insert(0, "7")
        ctk.CTkLabel(form, text="🍱 Lunch After", font=("Inter", 12)).grid(row=1, column=2, padx=(10, 5), pady=15, sticky="e")
        self.lunch_after = ctk.CTkEntry(form, width=120); self.lunch_after.grid(row=1, column=3, padx=(5, 20), pady=15, sticky="w"); self.lunch_after.insert(0, "4")

        ctk.CTkLabel(form, text="⏳ Lunch Dur (m)", font=("Inter", 12)).grid(row=2, column=0, padx=(20, 5), pady=15, sticky="e")
        self.lunch_dur = ctk.CTkEntry(form, width=120); self.lunch_dur.grid(row=2, column=1, padx=(5, 10), pady=15, sticky="w"); self.lunch_dur.insert(0, "40")
        ctk.CTkLabel(form, text="🎉 Activity Name", font=("Inter", 12)).grid(row=2, column=2, padx=(10, 5), pady=15, sticky="e")
        self.extra_act_name = ctk.CTkEntry(form, width=120); self.extra_act_name.grid(row=2, column=3, padx=(5, 20), pady=15, sticky="w"); self.extra_act_name.insert(0, "Extra Activity")

        days_frame = ctk.CTkFrame(scroll, fg_color="transparent"); days_frame.pack(fill="x", padx=20, pady=10)
        ctk.CTkLabel(days_frame, text="📅 Select Working Days", font=("Arial", 16, "bold")).pack(anchor="w", pady=5)
        self.working_day_checks = []
        for day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]:
            cb = ctk.CTkCheckBox(days_frame, text=day, hover_color=ACCENT, fg_color=ACCENT); cb.pack(anchor="w", padx=10, pady=2)
            if day in ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]: cb.select()
            self.working_day_checks.append((day, cb))

        sel_frame = ctk.CTkFrame(scroll, border_width=1, border_color=BORDER, corner_radius=25, fg_color=BG_CARD); sel_frame.pack(fill="x", padx=20, pady=10)
        ctk.CTkLabel(sel_frame, text="📦 Configure Academic Assets", font=("Inter", 18, "bold"), text_color=ACCENT).grid(row=0, column=0, columnspan=4, pady=15)
        sel_frame.grid_columnconfigure((0, 1, 2, 3), weight=1)

        # Asset Selectors
        self.teacher_checks = self.create_check_col(sel_frame, "Teachers", self.data["teachers"], 0, row_start=1)
        self.subject_checks = self.create_check_col(sel_frame, "Subjects", self.data["subjects"], 1, row_start=1)
        self.class_checks = self.create_check_col(sel_frame, "Classes", self.data["classes"], 2, row_start=1)
        self.lab_checks = self.create_check_col(sel_frame, "Labs", self.data["labs"], 3, row_start=1)

        ctk.CTkButton(scroll, text="✨ Analyze & Generate Timetable", command=self.generate_logic, height=55, font=("Inter", 16, "bold"), corner_radius=15, fg_color=ACCENT).pack(pady=40)

    def create_check_col(self, parent, title, items, col, row_start=0):
        checks = []
        ctk.CTkLabel(parent, text=title, font=("Inter", 14, "bold")).grid(row=row_start, column=col, pady=10)
        all_cb = ctk.CTkCheckBox(parent, text="All", font=("Inter", 11, "bold"), command=lambda: [cb.select() if all_cb.get() else cb.deselect() for _, cb in checks])
        all_cb.grid(row=row_start+1, column=col, sticky="w", padx=10, pady=2)
        for i, item in enumerate(items):
            cb = ctk.CTkCheckBox(parent, text=item); cb.grid(row=row_start+i+2, column=col, sticky="w", padx=10, pady=1)
            checks.append((item, cb))
        return checks

    def generate_logic(self, silent=False):
        teachers = [t for t, cb in self.teacher_checks if cb.get()]
        subjects = [s for s, cb in self.subject_checks if cb.get()]
        classes = [c for c, cb in self.class_checks if cb.get()]
        labs = [l for l, cb in self.lab_checks if cb.get()]
        days = [d for d, cb in self.working_day_checks if cb.get()]

        if not (teachers and subjects and classes and days):
            messagebox.showerror("Error", "Missing configuration selections!")
            return

        # Room Assignment: Respect manual choices, auto-assign the rest
        classrooms = self.data.get("classrooms", [])
        lab_rooms = self.data.get("lab_rooms", [])
        
        for i, cls in enumerate(classes):
            if cls not in self.class_room_map or self.class_room_map[cls] not in classrooms:
                self.class_room_map[cls] = classrooms[i % len(classrooms)] if classrooms else "N/A"

        try:
            n_periods, p_min, l_after, l_min = int(self.num_periods.get()), int(self.period_min.get()), int(self.lunch_after.get()), int(self.lunch_dur.get())
            start_time_base = self.start_time.get()
            ext_act = self.extra_act_name.get().strip() or "Extra Activity"
        except: messagebox.showerror("Error", "Invalid input settings!"); return

        self.generated_timetable = {day: {cls: [None] * (n_periods + 1) for cls in classes} for day in days}

        def get_best_room(cls, sub, is_lab=False):
            # 1. Check if this specific subject/lab is locked to a room
            locked_room = self.data.get("subject_rooms", {}).get(sub)
            if locked_room:
                # Validate if the locked room actually exists in our asset lists
                if (is_lab and locked_room in self.data.get("lab_rooms", [])) or \
                   (not is_lab and locked_room in self.data.get("classrooms", [])):
                    return locked_room
                # If locked room is invalid or not in the correct category, fall through to default logic

            # 2. If not locked, apply default assignment logic
            if is_lab and self.data.get("lab_rooms"): # For labs, pick a random lab room if not specifically locked
                return random.choice(self.data["lab_rooms"])
            
            # For theory subjects, use the class's assigned classroom
            return self.class_room_map.get(cls, "N/A")

        # Pre-assign teachers to (Class, Subject) to ensure 1 teacher per subject per class
        self.class_subject_teacher_map = {}
        all_subs = subjects + labs
        for cls in classes:
            for sub in all_subs:
                # Filter teachers by expertise
                experts = [t for t in teachers if sub in self.data.get("teacher_expertise", {}).get(t, [])]
                
                # ML-Driven Selection: Weight teachers by their preference_score (Continuous Learning)
                def get_score(t_name):
                    return self.teacher_scores.get(t_name, 1.0)

                if experts:
                    # Higher score = higher probability (Softmax-like heuristic)
                    experts.sort(key=get_score, reverse=True)
                    self.class_subject_teacher_map[(cls, sub)] = experts[0]
                else:
                    self.class_subject_teacher_map[(cls, sub)] = random.choice(teachers)

        # Special handling for T&P: Har class ke liye hafte mein keval 2 random din
        tp_subject = "T&P"
        has_tp = tp_subject in subjects
        tp_days_map = {}
        if has_tp:
            subjects.remove(tp_subject) # General pool se nikaal diya taaki manually handle ho
            for cls in classes:
                tp_days_map[cls] = random.sample(days, min(2, len(days)))

        # Constraint: Max consecutive classes per teacher
        MAX_CONSECUTIVE = 3

        for day in days:
            used_subjects_today = {cls: set() for cls in classes}
            busy_teachers = {i: set() for i in range(n_periods + 1)}
            teacher_consecutive_tracking = {t: 0 for t in teachers}
            teacher_class_count = {} # क्लास वार टीचर के लेक्चर्स का हिसाब रखने के लिए

            # Schedule fixed points
            for cls in classes: self.generated_timetable[day][cls][l_after] = {"subject": "LUNCH", "teacher": "-", "time": ""}
            if day == "Friday":
                l_idx = [i for i in range(n_periods+1) if i != l_after]
                if len(l_idx) >= 2:
                    for cls in classes:
                        for idx in l_idx[-2:]: self.generated_timetable[day][cls][idx] = {"subject": f"[ACTIVITY] {ext_act}", "teacher": "-", "time": ""}
            
            # Reset tracking on Lunch
            for t in teachers: teacher_consecutive_tracking[t] = 0

            # Labs (Double periods)
            if labs:
                for cls in classes:
                    valid_starts = [i for i in range(n_periods) if i != l_after and i+1 != l_after and i+1 <= n_periods]
                    random.shuffle(valid_starts)
                    for start_idx in valid_starts:
                        if self.generated_timetable[day][cls][start_idx] is None and self.generated_timetable[day][cls][start_idx+1] is None:
                            # Ensure two DIFFERENT lab subjects for the block
                            if len(labs) >= 2:
                                chosen_labs = random.sample(labs, 2)
                            else:
                                chosen_labs = [labs[0], labs[0]]

                            for i, idx in enumerate([start_idx, start_idx+1]):
                                lab_sub = chosen_labs[i]
                                # Us specific time slot ke liye available teacher dhoondein
                                t = self.class_subject_teacher_map.get((cls, lab_sub))
                                room = get_best_room(cls, lab_sub, is_lab=True)
                                
                                # Constraint check: Busy, Consecutive limits, and Max 2 per class
                                if t and t not in busy_teachers[idx] and teacher_consecutive_tracking.get(t, 0) < MAX_CONSECUTIVE and teacher_class_count.get((cls, t), 0) < 2:
                                    self.generated_timetable[day][cls][idx] = {"subject": f"[LAB] {lab_sub}", "teacher": t, "time": "", "room": room}
                                    busy_teachers[idx].add(t)
                                    teacher_class_count[(cls, t)] = teacher_class_count.get((cls, t), 0) + 1
                                    used_subjects_today[cls].add(lab_sub)
                            break

            # Theory
            for p_idx in range(n_periods + 1):
                if p_idx == l_after:
                    for t in teachers: teacher_consecutive_tracking[t] = 0
                    continue
                shuffled_cls = list(classes); random.shuffle(shuffled_cls)
                for cls in shuffled_cls:
                    if self.generated_timetable[day][cls][p_idx]: continue
                    
                    # T&P ke liye priority check (agar aaj ka din selected hai)
                    assigned_special = False
                    if has_tp and day in tp_days_map.get(cls, []) and tp_subject not in used_subjects_today[cls]:
                        t = self.class_subject_teacher_map.get((cls, tp_subject))
                        room = get_best_room(cls, tp_subject, is_lab=False)
                        if t and t not in busy_teachers[p_idx] and teacher_consecutive_tracking.get(t, 0) < MAX_CONSECUTIVE and teacher_class_count.get((cls, t), 0) < 2:
                            self.generated_timetable[day][cls][p_idx] = {"subject": f"[THEORY] {tp_subject}", "teacher": t, "time": "", "room": room}
                            busy_teachers[p_idx].add(t); used_subjects_today[cls].add(tp_subject)
                            teacher_class_count[(cls, t)] = teacher_class_count.get((cls, t), 0) + 1
                            assigned_special = True

                    if not assigned_special:
                        # Baki theory subjects ke liye purana logic
                        av_s = [s for s in subjects if s not in used_subjects_today[cls]]
                        fallback_s = [s for s in subjects if s not in av_s]
                        random.shuffle(av_s)
                        random.shuffle(fallback_s)
                        
                        found = False
                        for s in (av_s + fallback_s):
                            t = self.class_subject_teacher_map.get((cls, s))
                            room = get_best_room(cls, s, is_lab=False)
                            if t and t not in busy_teachers[p_idx] and teacher_consecutive_tracking.get(t, 0) < MAX_CONSECUTIVE and teacher_class_count.get((cls, t), 0) < 2:
                                self.generated_timetable[day][cls][p_idx] = {"subject": f"[THEORY] {s}", "teacher": t, "time": "", "room": room}
                                busy_teachers[p_idx].add(t); used_subjects_today[cls].add(s)
                                teacher_class_count[(cls, t)] = teacher_class_count.get((cls, t), 0) + 1
                                found = True
                                break
                        
                        # Fallback: If still empty, ignore the "Max 2 per class" rule to avoid FREE lecture
                        # Fallback: Trying to fill remaining slots while strictly respecting the Max 2 per class rule
                        if not found:
                            for s in (av_s + fallback_s):
                                t = self.class_subject_teacher_map.get((cls, s))
                                room = get_best_room(cls, s, is_lab=False)
                                if t and t not in busy_teachers[p_idx] and teacher_consecutive_tracking.get(t, 0) < MAX_CONSECUTIVE and teacher_class_count.get((cls, t), 0) < 2:
                                    self.generated_timetable[day][cls][p_idx] = {"subject": f"[THEORY] {s}", "teacher": t, "time": "", "room": room}
                                    busy_teachers[p_idx].add(t); used_subjects_today[cls].add(s)
                                    teacher_class_count[(cls, t)] = teacher_class_count.get((cls, t), 0) + 1
                                    break

                # Update consecutive tracking for all teachers after this period
                for t in teachers:
                    if t in busy_teachers[p_idx]:
                        teacher_consecutive_tracking[t] += 1
                    else:
                        teacher_consecutive_tracking[t] = 0

            # Cleanup and Time mapping
            # Class timing starts exactly at start_time_base for every day
            curr = datetime.strptime(start_time_base, "%H:%M")
            
            for p_idx in range(n_periods+1):
                dur = l_min if p_idx == l_after else p_min
                end = curr + timedelta(minutes=dur)
                t_str = f"{curr.strftime('%H:%M')} - {end.strftime('%H:%M')}"
                for cls in classes:
                    if not self.generated_timetable[day][cls][p_idx]: self.generated_timetable[day][cls][p_idx] = {"subject": "FREE", "teacher": "-", "time": t_str, "room": self.class_room_map.get(cls, "N/A")}
                    else: self.generated_timetable[day][cls][p_idx]["time"] = t_str
                curr = end

        # Create history directory if it doesn't exist
        history_dir = "timetable_history"
        os.makedirs(history_dir, exist_ok=True)

        # Generate a unique filename for this timetable
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        history_filename = os.path.join(history_dir, f"timetable_{timestamp_str}.json")

        # Save the full timetable and class_room_map to its own file
        with open(history_filename, 'w') as f:
            json.dump({
                "timetable": self.generated_timetable,
                "class_room_map": self.class_room_map
            }, f, indent=4)

        # Add metadata to self.history
        new_history_entry = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "filename": history_filename
        }
        self.history.insert(0, new_history_entry) # Add to top
        self.history = self.history[:10] # Keep last 10 records (configurable)

        self.calculate_fitness_score()
        self.save_data() # Timetable bante hi automatically save ho jayega
        self.show_results()

    def show_results(self):
        self.clear_main_frame()
        container = ctk.CTkFrame(self.main_container, fg_color="transparent"); container.pack(fill="both", expand=True)
        ctk.CTkLabel(container, text="✨ Weekly Timetable View", font=("Inter", 22, "bold"), text_color=ACCENT).pack(pady=5)

        action_bar = ctk.CTkFrame(container, fg_color=BG_CARD, corner_radius=15)
        action_bar.pack(side="bottom", fill="x", padx=15, pady=10)

        # Row 1: System Management & Intelligence (Left: System, Right: Adjustments)
        row1 = ctk.CTkFrame(action_bar, fg_color="transparent")
        row1.pack(fill="x", padx=15, pady=(10, 5))

        core_ops = ctk.CTkFrame(row1, fg_color="transparent")
        core_ops.pack(side="left")
        ctk.CTkButton(core_ops, text="💾 Save Changes", command=lambda: [self.sync_ui(), self.save_data(), messagebox.showinfo("Saved", "Edits saved permanently!")], fg_color=ACCENT, height=35, width=140).pack(side="left", padx=5)
        if self.current_user_role == 'admin':
            ctk.CTkButton(core_ops, text="🧬 Optimize (GA)", fg_color="#F59E0B", command=self.run_genetic_optimization, height=35, width=120).pack(side="left", padx=5)
        else:
            ctk.CTkLabel(core_ops, text=f"Fitness Score: {self.current_fitness}%", font=("Inter", 12, "bold")).pack(side="left", padx=10)

        emergency_ops = ctk.CTkFrame(row1, fg_color="transparent")
        emergency_ops.pack(side="right")
        ctk.CTkButton(emergency_ops, text="📊 Analytics", command=self.show_analytics, fg_color="#F59E0B", height=35, width=110).pack(side="left", padx=2)
        ctk.CTkButton(emergency_ops, text="🚫 Absent", command=self.show_absent_dialog, fg_color=DANGER, height=35, width=90).pack(side="left", padx=2)
        ctk.CTkButton(emergency_ops, text="🏠 Room", command=self.show_room_unavailable_dialog, fg_color="#F97316", height=35, width=90).pack(side="left", padx=2)
        ctk.CTkButton(emergency_ops, text="🔍 Free Slots", command=self.show_teacher_availability, fg_color="#3B82F6", height=35, width=110).pack(side="left", padx=2)

        # Row 2: Export & Communication (Centered)
        row2 = ctk.CTkFrame(action_bar, fg_color="transparent")
        row2.pack(fill="x", padx=15, pady=(5, 10))

        sharing_ops = ctk.CTkFrame(row2, fg_color="transparent")
        sharing_ops.pack(expand=True)
        ctk.CTkButton(sharing_ops, text="📄 PDF", command=self.export_pdf, height=32, width=80).pack(side="left", padx=4)
        ctk.CTkButton(sharing_ops, text="📊 Excel", command=self.export_excel, fg_color=SUCCESS, height=32, width=80).pack(side="left", padx=4)
        ctk.CTkButton(sharing_ops, text="📅 Calendar", command=self.export_ics, fg_color="#F59E0B", height=32, width=95).pack(side="left", padx=4)
        ctk.CTkButton(sharing_ops, text="📧 Email", command=self.send_emails_to_teachers, fg_color="#8B5CF6", height=32, width=85).pack(side="left", padx=4)
        ctk.CTkButton(sharing_ops, text="💬 WA", command=self.send_whatsapp_timetables_to_teachers, fg_color="#25D366", height=32, width=70).pack(side="left", padx=4)
        
        # Settings icons on the far right of row 2
        settings_frame = ctk.CTkFrame(row2, fg_color="transparent")
        settings_frame.place(relx=1.0, rely=0.5, anchor="e")
        ctk.CTkButton(settings_frame, text="💬 ⚙️", command=self.show_whatsapp_settings, fg_color="#475569", height=32, width=40).pack(side="left", padx=2)
        ctk.CTkButton(settings_frame, text="⚙️", command=self.show_email_settings, fg_color="#475569", height=32, width=40).pack(side="left", padx=2)

        scroll = ctk.CTkScrollableFrame(container, fg_color="transparent", border_width=0); scroll.pack(fill="both", expand=True, padx=10)
        self.edit_vars = {}

        all_days = list(self.generated_timetable.keys())
        if not all_days: return
        all_classes = sorted(list(self.generated_timetable[all_days[0]].keys()))

        # Conflict Detection Logic
        teacher_usage = {} # (day, period, teacher) -> count
        for day, cls_dict in self.generated_timetable.items():
            for cls_name, periods in cls_dict.items():
                for p_idx, p_data in enumerate(periods):
                    t = p_data.get("teacher", "-")
                    if t != "-":
                        key = (day, p_idx, t)
                        teacher_usage[key] = teacher_usage.get(key, 0) + 1

        for cls in all_classes:
            room_no = self.class_room_map.get(cls, "N/A")
            ctk.CTkLabel(scroll, text=f"🏫 CLASS: {cls} | 🏠 ROOM: {room_no}", font=("Inter", 18, "bold"), text_color=ACCENT).pack(pady=(20, 10), anchor="w", padx=5)
            
            for day in all_days:
                ctk.CTkLabel(scroll, text=f"🗓️ {day}", font=("Inter", 12, "bold"), text_color=TEXT_PALE).pack(pady=(5, 2), anchor="w", padx=15)
                tbl = ctk.CTkFrame(scroll, border_width=1, border_color="#CBD5E1", corner_radius=5, fg_color="white"); tbl.pack(fill="x", padx=15, pady=(0, 5))
                # Aligning columns: Time Slot (1), Subject (3), Teacher (2), Room (1)
                tbl.grid_columnconfigure(0, weight=1)
                tbl.grid_columnconfigure(1, weight=3)
                tbl.grid_columnconfigure(2, weight=2)
                tbl.grid_columnconfigure(3, weight=1)
                
                for col, txt in enumerate(["Time Slot", "Subject", "Teacher", "Room"]):
                    ctk.CTkLabel(tbl, text=txt, font=("Inter", 10, "bold"), text_color="#475569").grid(row=0, column=col, pady=8)
                
                periods = self.generated_timetable[day][cls]
                for i, p in enumerate(periods):
                    # Conflict check: Red if teacher is double-booked
                    is_conflict = teacher_usage.get((day, i, p["teacher"]), 0) > 1
                    
                    if is_conflict: bg = "#FEE2E2"
                    elif "[LAB]" in p["subject"]: bg = "#E0F2FE"
                    elif "[ACTIVITY]" in p["subject"]: bg = "#DCFCE7"
                    elif "LUNCH" in p["subject"]: bg = "#FEF3C7"
                    else: bg = "#F1F5F9" if i % 2 == 0 else "#FFFFFF"
                    
                    row_f = ctk.CTkFrame(tbl, fg_color=bg, corner_radius=0)
                    row_f.grid(row=i+1, column=0, columnspan=4, sticky="nsew", pady=1)
                    
                    # Matching internal row_f weights with parent tbl weights for perfect vertical alignment
                    row_f.grid_columnconfigure(0, weight=1)
                    row_f.grid_columnconfigure(1, weight=3)
                    row_f.grid_columnconfigure(2, weight=2)
                    row_f.grid_columnconfigure(3, weight=1)
                    
                    text_col = "#111827"
                    ctk.CTkLabel(row_f, text=p["time"], font=("Inter", 10), text_color=text_col).grid(row=0, column=0, sticky="nsew", padx=10, pady=5)
                    sv, tv, rv = ctk.StringVar(value=p["subject"]), ctk.StringVar(value=p["teacher"]), ctk.StringVar(value=p.get("room", "N/A"))
                    
                    ctk.CTkEntry(row_f, textvariable=sv, border_width=0, fg_color="transparent", height=32, font=("Inter", 10), text_color=text_col).grid(row=0, column=1, sticky="ew", padx=2)
                    ctk.CTkEntry(row_f, textvariable=tv, border_width=0, fg_color="transparent", height=32, font=("Inter", 10), text_color=text_col).grid(row=0, column=2, sticky="ew", padx=2)
                    ctk.CTkEntry(row_f, textvariable=rv, border_width=0, fg_color="transparent", height=32, font=("Inter", 10), text_color=text_col).grid(row=0, column=3, sticky="ew", padx=2)
                    
                    self.edit_vars[(day, cls, i)] = (sv, tv, rv)

    def calculate_fitness_score(self, silent=False):
        """Deep Analysis: Calculates a fitness score based on constraints."""
        score = 100
        teacher_load = {}
        teacher_usage = {} # (day, period, teacher)
        
        for day, classes in self.generated_timetable.items():
            for cls, periods in classes.items():
                for idx, p in enumerate(periods):
                    t = p.get('teacher', '-')
                    if t != '-':
                        teacher_load[t] = teacher_load.get(t, 0) + 1
                        # Check for overlaps (Conflicts)
                        key = (day, idx, t)
                        if key in teacher_usage:
                            score -= 15 # Heavy penalty for conflict
                        teacher_usage[key] = True
        
        if teacher_load:
            loads = list(teacher_load.values())
            std_dev = sum((x - sum(loads)/len(loads))**2 for x in loads) / len(loads)
            score -= int(std_dev) # Penalty for uneven workload
            
        if not silent:
            self.current_fitness = max(0, score)
        return max(0, score)

    def run_genetic_optimization(self):
        """GA Engine: Generates multiple versions and picks the fittest one."""
        def start_ga():
            best_tt = None
            best_score = -1
            best_room_map = None
            max_generations = 10
            
            self.after(0, lambda: messagebox.showinfo("GA Optimization", "Running Genetic Algorithm (10 generations)... Please wait."))

            for i in range(max_generations):
                self.generate_logic(silent=True)
                score = self.calculate_fitness_score(silent=True)
                
                if score > best_score:
                    best_score = score
                    best_tt = json.loads(json.dumps(self.generated_timetable))
                    best_room_map = json.loads(json.dumps(self.class_room_map))
                
                if best_score == 100:
                    break
            
            def update_ui():
                if best_tt:
                    self.generated_timetable = best_tt
                    self.class_room_map = best_room_map
                    self.calculate_fitness_score()
                    self.save_data()
                    self.show_results()
                    messagebox.showinfo("Optimization Complete", f"Best version selected!\nFitness Score: {best_score}/100")

            self.after(0, update_ui)

        threading.Thread(target=start_ga, daemon=True).start()

    def run_ml_diagnostics(self):
        """Executes ML algorithms to find patterns and predict risks."""
        stats = {}
        for day, classes in self.generated_timetable.items():
            for cls, periods in classes.items():
                consecutive = 0
                for p in periods:
                    t = p['teacher']
                    if t != '-':
                        if t not in stats: stats[t] = {'total': 0, 'max_consecutive': 0, 'sub_count': 1, 'room_changes': 0}
                        stats[t]['total'] += 1
        
        risks = self.ml_analyzer.predict_burnout(stats)
        report = "🧠 ML Diagnostic Report:\n" + "-"*30 + "\n"
        for t, risk in risks.items():
            status = "🔥 HIGH" if risk > 0.7 else "⚠️ MED" if risk > 0.4 else "✅ LOW"
            report += f"{t}: Risk Score {risk} [{status}]\n"
        messagebox.showinfo("ML Insights", report)

    def generate_ics_content(self, target_teacher=None):
        """Helper to generate ICS string. If target_teacher is provided, filters for them."""
        content = "BEGIN:VCALENDAR\nVERSION:2.0\nPRODID:-//SchedulerPro//Timetable//EN\n"
        for day, classes in self.generated_timetable.items():
            for cls, periods in classes.items():
                for p in periods:
                    if p["teacher"] == "-": continue
                    if target_teacher and p["teacher"] != target_teacher: continue
                    
                    start_time = p["time"].split(" - ")[0].replace(":", "") + "00"
                    content += "BEGIN:VEVENT\n"
                    content += f"SUMMARY:{p['subject']} ({cls})\n"
                    content += f"DESCRIPTION:Teacher: {p['teacher']}, Room: {p.get('room','N/A')}\n"
                    content += f"LOCATION:{p.get('room','N/A')}\n"
                    content += "END:VEVENT\n"
        content += "END:VCALENDAR"
        return content

    def export_ics(self):
        """Generates a standard iCalendar (.ics) file for the timetable and saves it."""
        path = filedialog.asksaveasfilename(defaultextension=".ics", filetypes=[("iCalendar", "*.ics")])
        if not path: return
        ics_text = self.generate_ics_content()
        with open(path, "w", encoding="utf-8") as f: f.write(ics_text)
        messagebox.showinfo("Success", "Calendar file exported!")

    def show_absent_dialog(self):
        """Opens a dialog to select multiple teachers to mark as absent."""
        if not self.generated_timetable: return

        # Find all teachers currently in the timetable
        active_teachers = set()
        for day in self.generated_timetable.values():
            for cls_data in day.values():
                for slot in cls_data:
                    if slot["teacher"] != "-":
                        active_teachers.add(slot["teacher"])

        if not active_teachers:
            messagebox.showinfo("Info", "No teachers currently assigned.")
            return

        dialog = ctk.CTkToplevel(self)
        dialog.title("Mark Teachers Absent")
        dialog.geometry("500x600")
        dialog.after(10, dialog.lift)

        ctk.CTkLabel(dialog, text="Select Absent Teachers", font=("Inter", 16, "bold")).pack(pady=(20, 10))
        
        t_scroll = ctk.CTkScrollableFrame(dialog, height=200)
        t_scroll.pack(fill="x", padx=20, pady=5)
        
        teacher_vars = {}
        for t in sorted(list(active_teachers)):
            var = ctk.BooleanVar()
            chk = ctk.CTkCheckBox(t_scroll, text=t, variable=var)
            chk.pack(anchor="w", padx=10, pady=2)
            teacher_vars[t] = var

        ctk.CTkLabel(dialog, text="Select Absent Days", font=("Inter", 14, "bold")).pack(pady=(15,5))
        
        all_generated_days = list(self.generated_timetable.keys())
        day_options = ["All Days"] + all_generated_days
        
        day_selection_vars = {}
        day_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        day_frame.pack(pady=5)
        
        for day in day_options:
            var = ctk.BooleanVar(value=True if day == "All Days" else False)
            chk = ctk.CTkCheckBox(day_frame, text=day, variable=var)
            chk.pack(side="left", padx=5)
            day_selection_vars[day] = var

        def apply_substitution():
            absent_teachers = [t for t, v in teacher_vars.items() if v.get()]
            if not absent_teachers:
                messagebox.showwarning("Warning", "Please select at least one teacher.")
                return

            selected_days = []
            if day_selection_vars["All Days"].get():
                selected_days = all_generated_days
            else:
                for day in all_generated_days:
                    if day_selection_vars[day].get():
                        selected_days.append(day)

            if not selected_days:
                messagebox.showwarning("Warning", "Please select at least one day.")
                return

            self.handle_substitution(absent_teachers, selected_days)
            dialog.destroy()
            messagebox.showinfo("Success", f"Reassigned classes for selected teachers.")

        ctk.CTkButton(dialog, text="Reassign Classes", command=apply_substitution, fg_color=ACCENT, height=40).pack(pady=20)

    def get_ai_optimized_substitute(self, subject, busy_teachers):
        """Calls the AI to find the best expert teacher who is not busy."""
        available_experts = []
        for t in self.data["teachers"]:
            if t not in busy_teachers:
                # Check if teacher has expertise in the subject
                if subject.replace("[SUB] ", "").replace("[THEORY] ", "") in self.data.get("teacher_expertise", {}).get(t, []):
                    available_experts.append(t)
        
        if available_experts:
            return random.choice(available_experts)
        
        # Fallback to any available teacher if no expert is free
        others = [t for t in self.data["teachers"] if t not in busy_teachers]
        return random.choice(others) if others else "-"

    def handle_substitution(self, absent_teachers, selected_days):
        """Reassigns slots belonging to multiple absent teachers to available substitutes."""
        days = list(self.generated_timetable.keys())
        classes = list(self.generated_timetable[days[0]].keys())
        n_periods = len(self.generated_timetable[days[0]][classes[0]]) - 1

        for day in selected_days: # Only iterate over selected days
            for p_idx in range(n_periods + 1):
                # Check which teachers are busy in THIS period across all classes
                busy_now = {self.generated_timetable[day][c][p_idx]["teacher"] for c in classes}
                busy_now.discard("-")
                # Add all absent teachers to busy list so they aren't picked as subs
                for at in absent_teachers:
                    busy_now.add(at)

                for cls in classes:
                    slot = self.generated_timetable[day][cls][p_idx]
                    if slot["teacher"] in absent_teachers:
                        # Find a teacher from the master list who is NOT busy right now
                        sub_teacher = self.get_ai_optimized_substitute(slot["subject"], busy_now)
                        if sub_teacher != "-":
                            slot["teacher"] = sub_teacher
                            # Subject is also reassigned to a theory subject for the new teacher
                            slot["subject"] = f"[SUB] {random.choice(self.data['subjects'])}"
                            busy_now.add(sub_teacher)
                        else:
                            slot["teacher"] = "-"
                            slot["subject"] = "FREE (No Substitute)"
        self.show_results()

    def show_room_unavailable_dialog(self):
        """Opens a dialog to select rooms that are broken or busy."""
        if not self.generated_timetable: return

        # Find all rooms currently mentioned in the timetable
        active_rooms = set()
        for day in self.generated_timetable.values():
            for cls_data in day.values():
                for slot in cls_data:
                    r = slot.get("room")
                    if r and r not in ["-", "N/A", "NO ROOM AVAILABLE"]:
                        active_rooms.add(r)

        if not active_rooms:
            messagebox.showinfo("Info", "No rooms currently assigned in the timetable.")
            return

        dialog = ctk.CTkToplevel(self)
        dialog.title("Mark Rooms Unavailable")
        dialog.geometry("500x600")
        dialog.after(10, dialog.lift)

        ctk.CTkLabel(dialog, text="Select Busy/Broken Rooms", font=("Inter", 16, "bold")).pack(pady=(20, 10))
        
        r_scroll = ctk.CTkScrollableFrame(dialog, height=200)
        r_scroll.pack(fill="x", padx=20, pady=5)
        
        room_vars = {}
        for r in sorted(list(active_rooms)):
            var = ctk.BooleanVar()
            chk = ctk.CTkCheckBox(r_scroll, text=r, variable=var)
            chk.pack(anchor="w", padx=10, pady=2)
            room_vars[r] = var

        ctk.CTkLabel(dialog, text="Select Affected Days", font=("Inter", 14, "bold")).pack(pady=(15,5))
        
        all_generated_days = list(self.generated_timetable.keys())
        day_selection_vars = {}
        day_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        day_frame.pack(pady=5)
        
        for day in ["All Days"] + all_generated_days:
            var = ctk.BooleanVar(value=True if day == "All Days" else False)
            chk = ctk.CTkCheckBox(day_frame, text=day, variable=var)
            chk.pack(side="left", padx=5)
            day_selection_vars[day] = var

        def apply_room_substitution():
            broken_rooms = [r for r, v in room_vars.items() if v.get()]
            if not broken_rooms:
                messagebox.showwarning("Warning", "Please select at least one room.")
                return

            selected_days = all_generated_days if day_selection_vars["All Days"].get() else [d for d in all_generated_days if day_selection_vars[d].get()]
            
            if not selected_days:
                messagebox.showwarning("Warning", "Please select at least one day.")
                return

            self.handle_room_substitution(broken_rooms, selected_days)
            dialog.destroy()
            messagebox.showinfo("Success", "Rooms substituted successfully where alternatives were available.")

        ctk.CTkButton(dialog, text="Substitute Rooms", command=apply_room_substitution, fg_color="#F97316", height=40).pack(pady=20)

    def handle_room_substitution(self, broken_rooms, selected_days):
        """Reassigns slots using broken rooms to other available rooms of the same type."""
        days = list(self.generated_timetable.keys())
        classes = list(self.generated_timetable[days[0]].keys())
        n_periods = len(self.generated_timetable[days[0]][classes[0]]) - 1

        for day in selected_days:
            for p_idx in range(n_periods + 1):
                # Track which rooms are busy in THIS specific period
                busy_now = {self.generated_timetable[day][c][p_idx].get("room") for c in classes}
                busy_now.update(set(broken_rooms)) # Broken rooms are definitely unavailable
                
                for cls in classes:
                    slot = self.generated_timetable[day][cls][p_idx]
                    if slot.get("room") in broken_rooms:
                        # Identify category: Classroom or Lab?
                        is_lab = "[LAB]" in slot["subject"]
                        pool = self.data["lab_rooms"] if is_lab else self.data["classrooms"]
                        
                        # Find an available room in the correct pool
                        available = [r for r in pool if r not in busy_now]
                        if available:
                            new_room = random.choice(available)
                            slot["room"] = new_room
                            busy_now.add(new_room) # Mark as used for next class in this period
                        else:
                            slot["room"] = "NO ROOM AVAILABLE"
        self.show_results()

    def show_email_settings(self):
        """UI to configure SMTP credentials saved in DB for direct emailing."""
        dialog = ctk.CTkToplevel(self); dialog.title("Email Configuration"); dialog.geometry("450x400"); dialog.after(10, dialog.lift)
        ctk.CTkLabel(dialog, text="⚙️ SMTP Configuration", font=("Inter", 20, "bold")).pack(pady=20)
        
        email_v = ctk.StringVar(); pwd_v = ctk.StringVar()
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_user'")
            r = c.fetchone(); email_v.set(r[0] if r else "")
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_pass'")
            r = c.fetchone(); pwd_v.set(r[0] if r else "")
            conn.close()
        except: pass

        ctk.CTkLabel(dialog, text="Your Gmail Address:").pack(padx=40, anchor="w")
        ctk.CTkEntry(dialog, textvariable=email_v, width=350, placeholder_text="example@gmail.com").pack(pady=5)
        ctk.CTkLabel(dialog, text="Google App Password (16 digits):").pack(padx=40, anchor="w", pady=(10,0))
        ctk.CTkEntry(dialog, textvariable=pwd_v, width=350, show="*", placeholder_text="abcd efgh ijkl mnop").pack(pady=5)

        def save():
            try:
                conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
                sql = "INSERT INTO metadata (meta_key, meta_value) VALUES (%s, %s) ON DUPLICATE KEY UPDATE meta_value = VALUES(meta_value)"
                c.execute(sql, ("smtp_user", email_v.get().strip()))
                c.execute(sql, ("smtp_pass", pwd_v.get().strip()))
                conn.commit(); conn.close()
                messagebox.showinfo("Success", "Settings saved directly to Database!"); dialog.destroy()
            except Exception as e: messagebox.showerror("Error", str(e))
        ctk.CTkButton(dialog, text="💾 Save Settings", command=save, fg_color=SUCCESS, height=40).pack(pady=30)

    def send_emails_to_teachers(self):
        """Opens a selection dialog to choose multiple teachers for emailing their schedules."""
        if not self.generated_timetable: 
            return messagebox.showwarning("Warning", "Generate a timetable first!")

        # उन टीचर्स की लिस्ट निकालें जिनका ईमेल 'Teacher Details' में सेव है
        teachers_with_email = [t for t in self.data["teachers"] if self.data["teacher_details"].get(t, {}).get("email")]

        if not teachers_with_email:
            return messagebox.showinfo("Info", "No teachers have emails configured in 'Teacher Details'.")

        # सिलेक्शन डायलॉग (Popup)
        dialog = ctk.CTkToplevel(self)
        dialog.title("Select Recipients")
        dialog.geometry("450x550")
        dialog.after(10, dialog.lift)

        ctk.CTkLabel(dialog, text="📧 Select Teachers to Notify", font=("Inter", 18, "bold")).pack(pady=20)
        
        scroll = ctk.CTkScrollableFrame(dialog, height=350)
        scroll.pack(fill="x", padx=20, pady=5)
        
        selection_vars = {}
        for t in sorted(teachers_with_email):
            var = ctk.BooleanVar(value=True) # डिफ़ॉल्ट रूप से सभी सिलेक्टेड
            email_addr = self.data['teacher_details'][t]['email']
            chk = ctk.CTkCheckBox(scroll, text=f"{t} ({email_addr})", variable=var)
            chk.pack(anchor="w", padx=10, pady=5)
            selection_vars[t] = var

        def start_sending():
            selected = [t for t, v in selection_vars.items() if v.get()]
            if not selected:
                messagebox.showwarning("Warning", "Please select at least one teacher.")
                return
            
            dialog.destroy()
            self.execute_email_sending(selected)

        ctk.CTkButton(dialog, text="Send to Selected Teachers", command=start_sending, 
                      fg_color="#8B5CF6", height=45, font=("Inter", 13, "bold")).pack(pady=20)

    def execute_email_sending(self, target_teachers):
        """Handles the batch SMTP process for chosen teachers in a background thread."""
        user, pwd = "", ""
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_user'")
            r = c.fetchone(); user = r[0] if r else ""
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_pass'")
            r = c.fetchone(); pwd = r[0] if r else ""
            conn.close()
        except: pass

        if not user or not pwd:
            return messagebox.showwarning("Setup Required", "Please configure Email Settings first.")

        def run_email_task():
            success, fail = 0, 0
            try:
                server = smtplib.SMTP("smtp.gmail.com", 587)
                server.starttls(); server.login(user, pwd)

                for t_name in target_teachers:
                    info = self.data["teacher_details"].get(t_name)
                    if not info or not info.get("email") or "@" not in info.get("email"):
                        print(f"Email Error: Invalid address for {t_name}")
                        fail += 1
                        continue
                    
                    recipient = info["email"].strip()
                    print(f"Attempting to send email to: {recipient}...")
                    
                    html_content = f"<h2>Weekly Schedule for {t_name}</h2><table border='1' style='border-collapse: collapse; width: 100%;'><tr><th>Day</th><th>Time</th><th>Class</th><th>Subject</th><th>Room</th></tr>"
                    found = False
                    
                    for day, classes in self.generated_timetable.items():
                        entries = []
                        for cls, periods in classes.items():
                            for p in periods:
                                if p["teacher"] == t_name:
                                    entries.append({"time": p["time"], "class": cls, "subject": p["subject"], "room": p.get("room", "N/A")})
                        
                        entries.sort(key=lambda x: x["time"])
                        for e in entries:
                            found = True
                            html_content += f"<tr><td>{day}</td><td>{e['time']}</td><td>{e['class']}</td><td>{e['subject']}</td><td>{e['room']}</td></tr>"
                    
                    html_content += "</table>"
                    if not found: continue

                    msg = MIMEMultipart()
                    msg['From'] = user; msg['To'] = recipient; msg['Subject'] = f"Your Weekly Schedule - {t_name}"
                    body = f"<html><body><p>Hello {t_name},</p><p>Here is your teaching schedule for the week:</p>{html_content}<p>Regards,<br>Scheduler Pro System</p></body></html>"
                    msg.attach(MIMEText(body, 'html'))
                    
                    # Generate and Attach ICS File
                    ics_data = self.generate_ics_content(t_name)
                    part = MIMEBase('application', "octet-stream")
                    part.set_payload(ics_data.encode('utf-8'))
                    encoders.encode_base64(part)
                    part.add_header('Content-Disposition', f'attachment; filename="{t_name}_schedule.ics"')
                    msg.attach(part)

                    try:
                        server.send_message(msg); success += 1
                    except: fail += 1

                server.quit()
                self.after(0, lambda: messagebox.showinfo("Email Status", f"Batch Mailing Complete!\nSuccessfully Sent: {success}\nFailed: {fail}"))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("SMTP Error", f"Connection failed: {str(e)}"))

        threading.Thread(target=run_email_task, daemon=True).start()

    def show_teacher_availability(self):
        """Opens a modal window showing free time slots for each teacher."""
        if not self.generated_timetable: return
        
        win = ctk.CTkToplevel(self)
        win.title("Teacher Availability")
        win.geometry("900x700")
        win.after(10, win.lift) # Ensure window stays on top

        ctk.CTkLabel(win, text="👨‍🏫 Teacher Free Slots", font=("Inter", 24, "bold"), text_color=ACCENT).pack(pady=20)
        
        container = ctk.CTkScrollableFrame(win, fg_color="transparent")
        ctk.CTkButton(win, text="Back to Timetable", command=lambda: [win.destroy(), self.show_results()]).pack(pady=10)
        container.pack(fill="both", expand=True, padx=20, pady=10)

        all_days = list(self.generated_timetable.keys())
        classes = list(self.generated_timetable[all_days[0]].keys())
        num_periods = len(self.generated_timetable[all_days[0]][classes[0]])

        # Calculate busy slots per teacher
        teacher_busy = {t: {d: [False]*num_periods for d in all_days} for t in self.data['teachers']}
        period_times = {d: [None]*num_periods for d in all_days}

        for day in all_days:
            for cls in classes:
                for p_idx, p_data in enumerate(self.generated_timetable[day][cls]):
                    period_times[day][p_idx] = p_data["time"]
                    t = p_data["teacher"]
                    if t != "-":
                        if t in teacher_busy:
                            teacher_busy[t][day][p_idx] = True

        for t in sorted(self.data['teachers']):
            t_card = ctk.CTkFrame(container, fg_color=BG_CARD, corner_radius=12, border_width=1, border_color="#334155")
            t_card.pack(fill="x", pady=10, padx=10)
            
            ctk.CTkLabel(t_card, text=f"Teacher: {t}", font=("Inter", 16, "bold"), text_color=ACCENT).pack(pady=10, padx=15, anchor="w")
            
            grid = ctk.CTkFrame(t_card, fg_color="transparent")
            grid.pack(fill="x", padx=15, pady=(0, 15))
            
            for d_idx, day in enumerate(all_days):
                free_slots = []
                for p_idx in range(num_periods):
                    if not teacher_busy[t][day][p_idx]:
                        free_slots.append(period_times[day][p_idx])
                
                slot_text = ", ".join(free_slots) if free_slots else "No free slots"
                ctk.CTkLabel(grid, text=f"{day}:", font=("Inter", 12, "bold"), text_color=TEXT_PALE).grid(row=d_idx, column=0, sticky="w", pady=2)
                ctk.CTkLabel(grid, text=slot_text, font=("Inter", 11), wraplength=600, justify="left").grid(row=d_idx, column=1, sticky="w", padx=10, pady=2)

    def sync_ui(self):
        """Updates the internal data and checks for real-time teacher overlaps."""
        conflicts = []
        teacher_schedule = {} # (day, period_index) -> set of teachers
        
        for (day, cls, i), (sv, tv, rv) in self.edit_vars.items():
            teacher = tv.get().strip()
            self.generated_timetable[day][cls][i]["subject"] = sv.get()
            self.generated_timetable[day][cls][i]["teacher"] = tv.get()
            self.generated_timetable[day][cls][i]["teacher"] = teacher
            self.generated_timetable[day][cls][i]["room"] = rv.get()
            
            if teacher != "-":
                key = (day, i)
                if key not in teacher_schedule:
                    teacher_schedule[key] = set()
                
                if teacher in teacher_schedule[key]:
                    conflicts.append(f"• {teacher} on {day} in slot {i+1}")
                else:
                    teacher_schedule[key].add(teacher)
        
        if conflicts:
            messagebox.showwarning("Conflict Warning", 
                                   "Teacher Overlap Detected:\n" + "\n".join(conflicts[:10]))

    def export_excel(self):
        if not pd: messagebox.showerror("Error", "Pandas missing!"); return
        self.sync_ui(); path = filedialog.asksaveasfilename(defaultextension=".xlsx")
        if not path: return
        try:
            all_days = list(self.generated_timetable.keys())
            all_classes = sorted(list(self.generated_timetable[all_days[0]].keys())) if all_days else []
            
            with pd.ExcelWriter(path) as writer:
                for cls in all_classes:
                    # Create a structured grid: Rows = Days, Cols = Time Slots
                    time_slots = [p['time'] for p in self.generated_timetable[all_days[0]][cls]]
                    df = pd.DataFrame(index=all_days, columns=time_slots)
                    
                    for day in all_days:
                        for p in self.generated_timetable[day][cls]:
                            cell_content = f"{p['subject']}\n({p['teacher']})\nRoom: {p.get('room','N/A')}"
                            df.at[day, p['time']] = cell_content
                    
                    df.to_excel(writer, sheet_name=f"Class {cls}")
                    
                    # Basic formatting can be added here via xlsxwriter if needed
            messagebox.showinfo("Success", "Saved!")
        except Exception as e: messagebox.showerror("Error", str(e))

    def export_pdf(self):
        self.sync_ui(); path = filedialog.asksaveasfilename(defaultextension=".pdf")
        if not path: return
        pdf = FPDF(orientation='L', unit='mm', format='A4') # Landscape for better fit
        all_days = list(self.generated_timetable.keys())
        all_classes = sorted(list(self.generated_timetable[all_days[0]].keys())) if all_days else []
        
        for cls in all_classes:
            pdf.add_page()
            pdf.set_font("Arial", 'B', 20)
            pdf.set_text_color(99, 102, 241) # Accent Color
            pdf.cell(0, 15, f"TIMETABLE: CLASS {cls}", ln=True, align='C')
            
            # Table Header
            pdf.set_font("Arial", 'B', 10)
            pdf.set_fill_color(99, 102, 241) # Indigo header
            pdf.set_text_color(255, 255, 255) # White text
            
            col_widths = [30, 45, 80, 70, 45] # Day, Time, Subject, Teacher, Room
            headers = ["Day", "Time Slot", "Subject", "Teacher", "Room"]
            for i, h in enumerate(headers):
                pdf.cell(col_widths[i], 10, h, 1, 0, 'C', True)
            pdf.ln()

            # Table Body
            pdf.set_text_color(0, 0, 0)
            pdf.set_font("Arial", '', 9)
            for day in all_days:
                for p in self.generated_timetable[day][cls]:
                    pdf.cell(col_widths[0], 10, day if p == self.generated_timetable[day][cls][0] else "", 1, 0, 'C')
                    pdf.cell(col_widths[1], 10, p['time'], 1, 0, 'C')
                    pdf.cell(col_widths[2], 10, p['subject'], 1, 0, 'L')
                    pdf.cell(col_widths[3], 10, p['teacher'], 1, 0, 'L')
                    pdf.cell(col_widths[4], 10, p.get('room','N/A'), 1, 0, 'C')
                    pdf.ln()
                    
        pdf.output(path); messagebox.showinfo("Success", "Saved!")

    def show_analytics(self):
        """Displays teacher workload analytics with a clean, non-scrollable Pie Chart."""
        if not self.generated_timetable:
            messagebox.showwarning("Warning", "Please generate a timetable first.")
            return

        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="📈 Workload Distribution", font=("Inter", 28, "bold")).pack(pady=15)
        
        nav_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        nav_frame.pack(pady=10)
        ctk.CTkButton(nav_frame, text="🏠 Dashboard", command=self.show_dashboard, width=120).pack(side="left", padx=10)
        ctk.CTkButton(nav_frame, text="📅 View Timetable", command=self.show_results, width=120).pack(side="left", padx=10)
        
        if SKLEARN_AVAILABLE:
            ctk.CTkButton(nav_frame, text="🧠 Run ML Diagnostics", fg_color=ACCENT, command=self.run_ml_diagnostics, width=160).pack(side="left", padx=10)
        else:
            ctk.CTkLabel(nav_frame, text="(Install scikit-learn for ML features)", font=("Inter", 10), text_color=TEXT_PALE).pack(side="left", padx=10)

        # Calculate Stats
        workload = {t: 0 for t in self.data['teachers']}
        for day in self.generated_timetable.values():
            for cls_data in day.values():
                for period in cls_data:
                    t = period['teacher']
                    if t in workload: workload[t] += 1

        teachers = [t for t, h in workload.items() if h > 0]
        hours = [h for h in workload.values() if h > 0]

        # Fixed frame (No scrolling)
        chart_container = ctk.CTkFrame(content_frame, fg_color=BG_CARD, corner_radius=20)
        chart_container.pack(fill="both", expand=True, padx=40, pady=20)

        if MATPLOTLIB_AVAILABLE and teachers:
            fig, ax = plt.subplots(figsize=(6, 5), dpi=100)
            fig.patch.set_facecolor('#1A1A22') # Match BG_CARD theme

            colors = ['#4F46E5', '#22C55E', '#F59E0B', '#EF4444', '#8B5CF6', '#EC4899', '#06B6D4']
            ax.set_facecolor('#1A1A22')
            ax.pie(hours, labels=teachers, autopct='%1.1f%%', textprops={'color':"w", 'fontsize':10}, 
                    startangle=140, colors=colors, wedgeprops={'edgecolor': '#1A1A22', 'linewidth': 1})
            ax.set_title("Periods per Teacher", color="w", pad=10, fontdict={'fontsize': 16, 'weight': 'bold'})

            plt.tight_layout()
            canvas = FigureCanvasTkAgg(fig, master=chart_container)
            canvas.draw()
            canvas.get_tk_widget().pack(fill="both", expand=True, padx=20, pady=20)
        elif not MATPLOTLIB_AVAILABLE:
            ctk.CTkLabel(chart_container, text="⚠️ Matplotlib not installed (pip install matplotlib)", 
                         text_color=DANGER, font=("Inter", 14)).pack(pady=100)
        else:
            ctk.CTkLabel(chart_container, text="No active workload data found.", font=("Inter", 14)).pack(pady=100)

    def show_ai_assistant(self):
        """UI for interacting with the NVIDIA AI about the timetable data."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="🤖 Smart AI Assistant ", 
                     font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(pady=20)
        
        chat_display = ctk.CTkTextbox(content_frame, corner_radius=15, fg_color=BG_CARD, border_width=1, border_color=BORDER, font=("Inter", 13))
        chat_display.pack(fill="both", expand=True, padx=40, pady=10)
        
        # Load History from DB
        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            c.execute("SELECT role, content FROM ai_history ORDER BY timestamp ASC LIMIT 20")
            for role, content in c.fetchall():
                prefix = "You: " if role == "user" else "AI: "
                chat_display.insert("end", f"{prefix}{content}\n\n")
            conn.close()
        except: pass
        
        if chat_display.get("1.0", "end").strip() == "":
            chat_display.insert("end", "AI: Hello! I am your advanced scheduler assistant. You can speak or type to manage everything.\n\n")
        
        chat_display.see("end")
        chat_display.configure(state="disabled")

        def clear_ai_chat_history():
            """Clears the AI chat history from the database and UI."""
            # Clear DB history
            try:
                conn = mysql.connector.connect(**self.db_config)
                c = conn.cursor()
                c.execute("DELETE FROM ai_history")
                conn.commit()
                conn.close()
            except Exception as e:
                print(f"Error clearing AI history from DB: {e}")

            # Clear UI chat display
            chat_display.configure(state="normal")
            chat_display.delete("1.0", "end")
            chat_display.insert("end", "AI: Hello! I am your advanced scheduler assistant. You can speak or type to manage everything.\n\n")
            chat_display.configure(state="disabled")
            chat_display.see("end")
            query_var.set("") # Clear the input entry as well
            messagebox.showinfo("Chat Reset", "AI chat history cleared.")


        def view_ai_history():
            """Shows a popup with previous searches."""
            history_win = ctk.CTkToplevel(self)
            history_win.title("Search History")
            history_win.geometry("400x500")
            history_win.after(10, history_win.lift)
            
            ctk.CTkLabel(history_win, text="🕒 Previous Searches", font=("Inter", 18, "bold")).pack(pady=10)
            h_scroll = ctk.CTkScrollableFrame(history_win)
            h_scroll.pack(fill="both", expand=True, padx=10, pady=10)
            
            try:
                conn = mysql.connector.connect(**self.db_config)
                c = conn.cursor()
                c.execute("SELECT content FROM ai_history WHERE role='user' ORDER BY timestamp DESC")
                for (content,) in c.fetchall():
                    btn = ctk.CTkButton(h_scroll, text=content[:40] + "...", anchor="w", 
                                        fg_color=CARD_INNER, text_color=TEXT_MAIN,
                                        command=lambda c=content: [query_var.set(c), history_win.destroy()])
                    btn.pack(fill="x", pady=2)
                conn.close()
            except: pass

        input_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        input_frame.pack(fill="x", padx=40, pady=20)

        query_var = ctk.StringVar()
        entry = ctk.CTkEntry(input_frame, textvariable=query_var, placeholder_text="Ask AI or use the Microphone...", 
                             height=45, border_color=BORDER)
        entry.pack(side="left", fill="x", expand=True, padx=(0, 10))

        # History Button next to the input
        hist_btn = ctk.CTkButton(input_frame, text="🕒", width=50, height=45, fg_color=CARD_INNER, command=view_ai_history)
        hist_btn.pack(side="left", padx=2)
        
        # Reset Chat Button
        reset_btn = ctk.CTkButton(input_frame, text="🔄 Reset Chat", command=clear_ai_chat_history, width=100, height=45, fg_color=DANGER)
        reset_btn.pack(side="right", padx=5)

        def start_voice_input():
            if not sr:
                messagebox.showerror("Error", "SpeechRecognition library not found. Install it with 'pip install speechrecognition'")
                return
            
            def listen():
                r = sr.Recognizer()
                # Optimization for faster and accurate recognition
                r.energy_threshold = 300 
                r.dynamic_energy_threshold = True
                
                try:
                    with sr.Microphone() as source:
                        # Visual indicator: Change button color and text
                        self.after(0, lambda: mic_btn.configure(fg_color=DANGER, text="🛑"))
                        self.after(0, lambda: query_var.set("Listening... (Speak now)"))
                        
                        r.adjust_for_ambient_noise(source, duration=0.8)
                        audio = r.listen(source, timeout=5, phrase_time_limit=10)
                        
                        self.after(0, lambda: query_var.set("Processing..."))
                        # Specified language for better Hinglish support
                        text = r.recognize_google(audio, language="en-IN")
                        self.after(0, lambda: query_var.set(text))
                except sr.UnknownValueError:
                    self.after(0, lambda: query_var.set("Could not understand audio"))
                except sr.RequestError as e:
                    self.after(0, lambda: query_var.set(f"Speech service error: {e}"))
                except Exception as e:
                    self.after(0, lambda: query_var.set(""))
                    print(f"Speech Recognition Error: {e}")
                finally:
                    # Reset button to original state
                    self.after(0, lambda: mic_btn.configure(fg_color=CARD_INNER, text="🎤"))

            threading.Thread(target=listen, daemon=True).start()

        mic_btn = ctk.CTkButton(input_frame, text="🎤", width=50, height=45, fg_color=CARD_INNER, command=start_voice_input)
        mic_btn.pack(side="left", padx=5)

        def send_to_ai(event=None):
            prompt = query_var.get().strip()
            if not prompt: return
            
            chat_display.configure(state="normal")
            chat_display.insert("end", f"You: {prompt}\n")
            chat_display.insert("end", "AI: Analyzing Patterns (ML Engine Active)...\n")
            chat_display.see("end")
            chat_display.configure(state="disabled")
            
            # Save prompt to history
            try:
                conn = mysql.connector.connect(**self.db_config)
                c = conn.cursor()
                c.execute("INSERT INTO ai_history (role, content, timestamp) VALUES (%s, %s, NOW())", ("user", prompt))
                conn.commit()
                conn.close()
            except: pass

            def run_query():
                # Background thread to prevent UI from freezing/crashing
                response = self.ai.ask(prompt, self.data)
                # Process commands if any
                final_msg, has_actions = self.process_ai_commands(response)
                self.after(0, lambda: update_ui(final_msg, has_actions))

            def update_ui(response, has_actions):
                chat_display.configure(state="normal")
                chat_display.insert("end", f"AI: {response}\n\n")
                # Save AI response to history
                try:
                    conn = mysql.connector.connect(**self.db_config)
                    c = conn.cursor()
                    c.execute("INSERT INTO ai_history (role, content, timestamp) VALUES (%s, %s, NOW())", ("assistant", response))
                    conn.commit()
                    conn.close()
                except: pass

                if has_actions:
                    chat_display.insert("end", "✨ [System: AI actions executed successfully!]\n\n", "success")
                    chat_display.tag_config("success", foreground=SUCCESS)
                chat_display.configure(state="disabled")
                chat_display.see("end")
                query_var.set("")

            threading.Thread(target=run_query, daemon=True).start()

        entry.bind("<Return>", send_to_ai)
        ctk.CTkButton(input_frame, text="Ask AI", command=send_to_ai, width=100, height=45, fg_color=ACCENT).pack(side="right", padx=(0, 5))

    def process_ai_commands(self, response_text):
        """Parses the AI response for special command blocks and executes them."""
        if "---COMMANDS---" not in response_text:
            return response_text, False
        
        parts = response_text.split("---COMMANDS---")
        clean_text = parts[0].strip()
        # Cleaning JSON string from potential backticks or extra text added by AI
        cmd_json_str = parts[1].strip().replace("```json", "").replace("```", "").strip()
        
        try:
            commands = json.loads(cmd_json_str)
            executed = False
            for cmd in commands:
                ctype = cmd.get("type")
                if ctype == "add":
                    cat, name = cmd.get("category"), cmd.get("name")
                    if cat in self.data and name: # Fixing the delete/add matching
                        # Prevent duplicate entries case-insensitively
                        if not any(x.lower() == name.lower() for x in self.data[cat]):
                            self.data[cat].append(name)
                            executed = True
                elif ctype == "delete":
                    cat, name = cmd.get("category"), cmd.get("name") # Better delete matching
                    if cat in self.data and name:
                        target_name = next((x for x in self.data[cat] if x.lower() == name.lower()), None)
                        if target_name:
                            if self._delete_item_internal(cat, target_name):
                                executed = True; print("accept")
                elif ctype == "teacher_detail":
                    name = cmd.get("name")
                    target = next((x for x in self.data["teachers"] if x.lower() == name.lower()), None)
                    if target:
                        if target not in self.data["teacher_details"]: self.data["teacher_details"][target] = {}
                        if cmd.get("email"): self.data["teacher_details"][target]["email"] = cmd.get("email")
                        if cmd.get("phone"): self.data["teacher_details"][target]["phone"] = cmd.get("phone")
                        executed = True
                elif ctype == "substitute":
                    absent_t = cmd.get("absent")
                    day = cmd.get("day", "All Days")
                    self.handle_substitution([absent_t], [day] if day != "All Days" else list(self.generated_timetable.keys()))
                    executed = True
                elif ctype == "change_room":
                    cls, r = cmd.get("class"), cmd.get("room")
                    self.class_room_map[cls] = r
                    executed = True
                elif ctype == "generate":
                    self.generate_logic()
                    executed = True
                elif ctype == "expertise":
                    t_name, subs = cmd.get("teacher"), cmd.get("subjects", [])
                    target_teacher = next((x for x in self.data["teachers"] if x.lower() == t_name.lower()), None)
                    if target_teacher:
                        # Map provided subjects to existing assets case-insensitively
                        valid_subs = []
                        for s in subs:
                            match = next((x for x in (self.data["subjects"] + self.data["labs"]) if x.lower() == s.lower()), None)
                            if match: valid_subs.append(match)
                        self.data["teacher_expertise"][target_teacher] = valid_subs
                        executed = True
                elif ctype == "link_room":
                    sub_name, r_name = cmd.get("subject"), cmd.get("room")
                    target_sub = next((x for x in (self.data["subjects"] + self.data["labs"]) if x.lower() == sub_name.lower()), None)
                    target_room = next((x for x in (self.data["classrooms"] + self.data["lab_rooms"]) if x.lower() == r_name.lower()), None)
                    if target_sub and target_room:
                        self.data["subject_rooms"][target_sub] = target_room
                        executed = True
            
            if executed:
                self.save_data()
                return clean_text, True
        except Exception as e:
            print(f"AI Command Error: {e}")
        return clean_text, False

    def show_teacher_details(self):
        """UI for managing extra teacher details like Email and Phone."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="📋 Teacher Detail Management", font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(pady=20)
        
        ctk.CTkButton(content_frame, text="⬅ Back to Dashboard", command=self.show_dashboard, 
                      fg_color="transparent", text_color=ACCENT, font=("Inter", 13, "bold"), 
                      hover_color=BG_CARD, width=160).pack(pady=(0, 10))

        main_scroll = ctk.CTkScrollableFrame(content_frame, fg_color="transparent")
        main_scroll.pack(fill="both", expand=True, padx=20)

        # Input Card
        input_card = ctk.CTkFrame(main_scroll, fg_color=BG_CARD, corner_radius=20, border_width=1, border_color=BORDER)
        input_card.pack(fill="x", pady=15, padx=10)
        input_card.grid_columnconfigure(1, weight=1)
        
        # Label with Entry fields for clarity
        ctk.CTkLabel(input_card, text="Select Teacher Name:", font=("Inter", 14, "bold")).grid(row=0, column=0, padx=20, pady=10, sticky="w")
        teacher_list = self.data["teachers"] if self.data["teachers"] else ["Add Teachers First"]
        teacher_var = ctk.StringVar(value=teacher_list[0])
        ctk.CTkOptionMenu(input_card, variable=teacher_var, values=teacher_list, width=250).grid(row=0, column=1, padx=20, pady=10, sticky="w")

        ctk.CTkLabel(input_card, text="Enter Email ID:", font=("Inter", 14, "bold")).grid(row=1, column=0, padx=20, pady=10, sticky="w")
        email_var = ctk.StringVar()
        ctk.CTkEntry(input_card, textvariable=email_var, placeholder_text="e.g. abhishek@school.com", width=350).grid(row=1, column=1, padx=20, pady=10, sticky="w")

        ctk.CTkLabel(input_card, text="Enter Contact No:", font=("Inter", 14, "bold")).grid(row=2, column=0, padx=20, pady=10, sticky="w")
        phone_var = ctk.StringVar()
        ctk.CTkEntry(input_card, textvariable=phone_var, placeholder_text="e.g. +91 9876543210", width=350).grid(row=2, column=1, padx=20, pady=10, sticky="w")

        def save_details():
            name = teacher_var.get()
            email = email_var.get().strip()
            phone = phone_var.get().strip()
            
            if name == "Add Teachers First":
                messagebox.showerror("Error", "Please add teachers in 'Manage Assets' first!")
                return

            self.data["teacher_details"][name] = {"email": email, "phone": phone}
            self.save_data()
            self.show_teacher_details()
            messagebox.showinfo("Success", f"Details for {name} updated successfully.")

        ctk.CTkButton(input_card, text="💾 Save Teacher Details", command=save_details, 
                      fg_color=SUCCESS, height=40, font=("Inter", 13, "bold")).grid(row=3, column=0, columnspan=2, pady=20)

        # List existing details
        ctk.CTkLabel(main_scroll, text="Stored Teacher Information", font=("Inter", 18, "bold"), text_color=ACCENT).pack(pady=(20, 10), padx=20, anchor="w")

        for name, info in self.data.get("teacher_details", {}).items():
            row = ctk.CTkFrame(main_scroll, fg_color=CARD_INNER, corner_radius=12, border_width=1, border_color=BORDER)
            row.pack(fill="x", pady=5, padx=10)
            
            txt = f"👤 {name.upper()}   |   📧 {info['email'] if info['email'] else 'No Email'}   |   📞 {info['phone'] if info['phone'] else 'No Contact'}"
            ctk.CTkLabel(row, text=txt, font=("Inter", 14), text_color=TEXT_MAIN).pack(side="left", padx=20, pady=15)
            
            ctk.CTkButton(row, text="🗑️", width=40, height=35, fg_color="transparent", text_color=DANGER,
                          hover_color="#450a0a", command=lambda n=name: self.delete_teacher_detail(n)).pack(side="right", padx=10)
            ctk.CTkButton(row, text="✏️", width=40, height=35, fg_color="transparent", text_color=ACCENT,
                          command=lambda n=name, i=info: self.edit_teacher_detail_dialog(n, i)).pack(side="right", padx=5)
            ctk.CTkButton(row, text="⭐ Prefs", width=60, height=35, fg_color="#334155",
                          command=lambda n=name: self.show_manual_preferences_dialog(n)).pack(side="right", padx=5)

    def edit_teacher_detail_dialog(self, name, info):
        """Dialog to edit existing teacher details."""
        dialog = ctk.CTkToplevel(self)
        dialog.title(f"Edit Details: {name}")
        dialog.geometry("400x350")
        dialog.after(10, dialog.lift)

        ctk.CTkLabel(dialog, text=f"Update info for {name}", font=("Inter", 16, "bold")).pack(pady=20)
        
        e_var = ctk.StringVar(value=info.get('email', ''))
        p_var = ctk.StringVar(value=info.get('phone', ''))
        
        ctk.CTkLabel(dialog, text="Email:").pack(anchor="w", padx=50)
        ctk.CTkEntry(dialog, textvariable=e_var, width=300).pack(pady=5)
        ctk.CTkLabel(dialog, text="Phone:").pack(anchor="w", padx=50)
        ctk.CTkEntry(dialog, textvariable=p_var, width=300).pack(pady=5)
        
        def save():
            self.data["teacher_details"][name] = {"email": e_var.get().strip(), "phone": p_var.get().strip()}
            self.save_data()
            dialog.destroy()
            self.show_teacher_details()
            messagebox.showinfo("Success", "Information updated.")
            
        ctk.CTkButton(dialog, text="Save Changes", command=save, fg_color=SUCCESS).pack(pady=20)

    def delete_teacher_detail(self, name):
        if messagebox.askyesno("Confirm", f"Move {name}'s details to Recycle Bin?"):
            try:
                conn = mysql.connector.connect(**self.db_config)
                c = conn.cursor()
                
                # Move to recycle bin
                info = self.data["teacher_details"].get(name, {})
                original_data = {"name": name, "email": info.get("email"), "phone": info.get("phone")}
                c.execute("INSERT INTO deleted_assets (category, item_name, original_json_data, deleted_at) VALUES (%s, %s, %s, NOW())",
                          ("teacher_details", name, json.dumps(original_data)))
                
                c.execute("DELETE FROM teacher_details WHERE name = %s", (name,))
                conn.commit()
                conn.close()
                
                if name in self.data["teacher_details"]:
                    del self.data["teacher_details"][name]
                
                self.show_teacher_details()
                messagebox.showinfo("Success", "Moved to Recycle Bin.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to delete: {str(e)}")

    def show_manual_preferences_dialog(self, teacher_name):
        """Portal for teachers to set manual scheduling preferences."""
        dialog = ctk.CTkToplevel(self); dialog.title(f"Preferences: {teacher_name}"); dialog.geometry("450x300")
        ctk.CTkLabel(dialog, text=f"Set Scheduling Preferences for {teacher_name}", font=("Inter", 14, "bold")).pack(pady=10)
        
        current_pref = self.data.get("manual_preferences", {}).get(teacher_name, "")
        txt = ctk.CTkTextbox(dialog, height=120); txt.pack(fill="x", padx=20, pady=10); txt.insert("1.0", current_pref)
        
        def save():
            pref = txt.get("1.0", "end-1c").strip()
            try:
                conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
                c.execute("INSERT INTO manual_preferences (teacher_name, pref_text) VALUES (%s, %s) ON DUPLICATE KEY UPDATE pref_text = VALUES(pref_text)", (teacher_name, pref))
                conn.commit(); conn.close()
                self.data["manual_preferences"][teacher_name] = pref
                dialog.destroy()
            except Exception as e: messagebox.showerror("Error", str(e))
            
        ctk.CTkButton(dialog, text="Save Preferences", command=save, fg_color=SUCCESS).pack(pady=10)

    def show_history(self):
        """Displays the history of generated timetables."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="📜 Timetable History", font=("Inter", 28, "bold")).pack(pady=20)
        
        ctk.CTkButton(content_frame, text="⬅ Back to Dashboard", command=self.show_dashboard, 
                      fg_color="transparent", text_color=ACCENT, font=("Inter", 13, "bold"), 
                      hover_color=BG_CARD, width=160).pack(pady=(0, 10))

        if not hasattr(self, "history") or not self.history:
            ctk.CTkLabel(content_frame, text="No previous records found in history.", font=("Inter", 16)).pack(pady=20)
            return

        scroll = ctk.CTkScrollableFrame(content_frame, fg_color=BG_CARD, corner_radius=20)
        scroll.pack(fill="both", expand=True, padx=40, pady=20)

        for i, entry in enumerate(self.history):
            row = ctk.CTkFrame(scroll, fg_color=CARD_INNER, corner_radius=12, border_width=1, border_color="#334155")
            row.pack(fill="x", pady=8, padx=10)
            
            ctk.CTkLabel(row, text=f"🕒 {entry['timestamp']}", font=("Inter", 14, "bold")).pack(side="left", padx=20, pady=15)
            
            btn_del = ctk.CTkButton(row, text="🗑️", width=40, fg_color=DANGER, command=lambda idx=i: self.delete_history_entry(idx))
            btn_del.pack(side="right", padx=10)
            
            btn_view = ctk.CTkButton(row, text="👁️ View", width=80, command=lambda idx=i: self.view_history_entry(idx), fg_color=ACCENT)
            btn_view.pack(side="right", padx=10)
        
        ctk.CTkButton(content_frame, text="🗑️ Clear All History", fg_color=DANGER, command=self.clear_all_history).pack(pady=20)

    def view_history_entry(self, index):
        entry = self.history[index]
        history_filename = entry.get("filename")
        
        if not history_filename or not os.path.exists(history_filename):
            messagebox.showerror("Error", "History file not found. It might have been deleted.")
            self.history.pop(index)
            self.save_data()
            self.show_history()
            return

        try:
            with open(history_filename, 'r') as f:
                historical_data = json.load(f)
            self.generated_timetable = historical_data["timetable"]
            self.class_room_map = historical_data["class_room_map"]
            self.show_results()
        except Exception as e:
            messagebox.showerror("Error", f"Failed to load history: {str(e)}")

    def delete_history_entry(self, index):
        if messagebox.askyesno("Confirm", "Delete this record from history?"):
            entry = self.history.pop(index)
            filename = entry.get("filename")
            if filename and os.path.exists(filename):
                os.remove(filename)
            self.save_data()
            self.show_history()

    def clear_all_history(self):
        if messagebox.askyesno("Confirm", "Are you sure you want to delete ALL history?"):
            for entry in self.history:
                filename = entry.get("filename")
                if filename and os.path.exists(filename):
                    os.remove(filename)
            self.history = []
            self.save_data()
            self.show_history()

    def show_feedback(self):
        """Displays feedback received from teachers regarding their schedules."""
        self.clear_main_frame()
        content_frame = ctk.CTkFrame(self.main_container, fg_color="transparent")
        self.animate_content(content_frame)

        ctk.CTkLabel(content_frame, text="💬 Teacher Feedback Inbox", font=("Inter", 28, "bold"), text_color=TEXT_MAIN).pack(pady=20)
        
        top_btns = ctk.CTkFrame(content_frame, fg_color="transparent")
        top_btns.pack(fill="x", padx=40)
        
        ctk.CTkButton(top_btns, text="⬅ Back to Dashboard", command=self.show_dashboard, 
                      fg_color="transparent", text_color=ACCENT, font=("Inter", 13, "bold"), 
                      hover_color=BG_CARD, width=150).pack(side="left")

        btn_frame = ctk.CTkFrame(content_frame, fg_color="transparent")
        btn_frame.pack(fill="x", padx=40)
        
        ctk.CTkButton(btn_frame, text="🗑️ Delete All Feedback", command=self.delete_all_feedback, 
                      fg_color=DANGER, height=40, width=150).pack(side="right", padx=5)

        self.feedback_scroll = ctk.CTkScrollableFrame(content_frame, fg_color=BG_CARD, corner_radius=20, border_color=BORDER, border_width=1)
        self.feedback_scroll.pack(fill="both", expand=True, padx=40, pady=10)

        self.refresh_feedback_ui()
        
        # Auto-Sync on load (Background)
        self.sync_feedback_task(silent=True)

    def sync_feedback_task(self, silent=False):
        """Starts the email syncing process in a background thread."""
        threading.Thread(target=self.fetch_emails_as_feedback, args=(silent,), daemon=True).start()
        if not silent:
            messagebox.showinfo("Syncing", "Checking your inbox for teacher replies...")

    def fetch_emails_as_feedback(self, silent=False):
        """Connects to Gmail via IMAP and retrieves replies from teachers."""
        user, pwd = "", ""
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_user'")
            res_user = c.fetchone()
            user = res_user[0] if res_user else ""
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_pass'")
            res_pass = c.fetchone()
            pwd = res_pass[0] if res_pass else ""
            conn.close()
        except: return

        if not user or not pwd: return

        try:
            # Connect to Gmail IMAP
            mail = imaplib.IMAP4_SSL("imap.gmail.com")
            mail.login(user, pwd)
            mail.select("inbox")

            # Only search UNSEEN messages to prevent reappearing after deletion
            status, messages = mail.search(None, 'UNSEEN')
            if status != "OK": return

            msg_ids = messages[0].split()
            # Increase search depth to last 50 emails and process newest first
            last_ids = msg_ids[-50:] if len(msg_ids) > 50 else msg_ids
            last_ids.reverse() 

            try:
                db = mysql.connector.connect(**self.db_config)
                cur = db.cursor()
            except: return
            new_count = 0
            print("--- Starting Email Sync ---")

            for num in last_ids:
                try:
                    # Mark as seen explicitly to prevent re-fetching after sync
                    mail.store(num, '+FLAGS', '\\Seen')
                    status, data = mail.fetch(num, "(RFC822)")
                    if status != "OK": continue

                    for response_part in data:
                        if isinstance(response_part, tuple):
                            msg = email.message_from_bytes(response_part[1])
                            from_header = msg.get('from', '')
                            sender_email = email.utils.parseaddr(from_header)[1].lower().strip()
                            
                            # Filter out system emails (bounces, auto-replies, mailer-daemon)
                            if "mailer-daemon" in sender_email or "postmaster" in sender_email:
                                continue
                            
                            # Match sender email with teacher details
                            teacher_name = None
                            for name, info in self.data["teacher_details"].items():
                                if info.get("email", "").lower().strip() == sender_email:
                                    teacher_name = name
                                    break
                            
                            print(f"Checking email from: {sender_email} -> Match: {teacher_name}")
                            
                            if teacher_name:
                                # Robust Body Extraction
                                body = ""
                                try:
                                    if msg.is_multipart():
                                        for part in msg.walk():
                                            if part.get_content_type() == "text/plain":
                                                charset = part.get_content_charset() or 'utf-8'
                                                body = part.get_payload(decode=True).decode(charset, errors='replace')
                                                break
                                    else:
                                        charset = msg.get_content_charset() or 'utf-8'
                                        body = msg.get_payload(decode=True).decode(charset, errors='replace')
                                except: continue

                                clean_body = body.strip()
                                if clean_body:
                                    sentiment, issue_type = self.ai.analyze_sentiment(clean_body)
                                    # Check for duplicates (last 1 minute)
                                    cur.execute("SELECT id FROM teacher_feedback WHERE teacher_name = %s AND reason = %s AND timestamp > NOW() - INTERVAL 1 MINUTE", 
                                                (teacher_name, clean_body))
                                    if not cur.fetchone():
                                        cur.execute("INSERT INTO teacher_feedback (teacher_name, reason, sentiment, timestamp) VALUES (%s, %s, %s, NOW())", 
                                                    (teacher_name, f"[{issue_type}] {clean_body}", sentiment))
                                        db.commit()

                                        # Enhanced Learning: Penalty is higher for Urgent/Conflict issues
                                        penalty = -0.5 if sentiment == "Urgent" or issue_type == "Conflict" else -0.3 if sentiment == "Negative" else 0.2
                                        score_adj = penalty if sentiment != "Positive" else 0.2
                                        cur.execute("INSERT INTO teacher_preferences (teacher_name, preference_score) VALUES (%s, %s) ON DUPLICATE KEY UPDATE preference_score = preference_score + %s",
                                                    (teacher_name, 1.0 + score_adj, score_adj))
                                        db.commit()
                                        new_count += 1
                except Exception as e:
                    print(f"Error processing email {num}: {e}")
                    continue
            
            db.close()
            mail.close()
            mail.logout()
            
            # UI Notification
            if not silent or new_count > 0:
                msg_text = f"Sync Complete! Found {new_count} new feedback(s)." if new_count > 0 else "Sync Complete! No new feedback found."
                self.after(0, lambda: messagebox.showinfo("Email Sync", msg_text))
            self.after(0, self.refresh_feedback_ui)
        except Exception as e:
            print(f"IMAP Error: {e}")

    def refresh_feedback_ui(self):
        """Reloads the feedback list in the UI."""
        for widget in self.feedback_scroll.winfo_children():
            widget.destroy()
            
        scroll = self.feedback_scroll

        # Adding a simulation form for testing (since real email polling is not yet implemented)
        mock_frame = ctk.CTkFrame(scroll, fg_color=CARD_INNER, corner_radius=12)
        mock_frame.pack(fill="x", padx=10, pady=10)
        ctk.CTkLabel(mock_frame, text="Add New Feedback (Simulation)", font=("Inter", 14, "bold"), text_color=ACCENT).pack(pady=5)
        
        t_name_var = ctk.StringVar()
        t_reason_var = ctk.StringVar()
        
        ctk.CTkEntry(mock_frame, textvariable=t_name_var, placeholder_text="Teacher Name", width=200).pack(side="left", padx=10, pady=10)
        ctk.CTkEntry(mock_frame, textvariable=t_reason_var, placeholder_text="Enter Reason/Issue...", width=400).pack(side="left", padx=10, pady=10)
        
        def save_mock_feedback():
            name, reason = t_name_var.get().strip(), t_reason_var.get().strip()
            if name and reason:
                try:
                    conn = mysql.connector.connect(**self.db_config)
                    c = conn.cursor()
                    c.execute("INSERT INTO teacher_feedback (teacher_name, reason, sentiment, timestamp) VALUES (%s, %s, %s, NOW())", (name, reason, "Manual"))
                    conn.commit(); conn.close()
                    t_name_var.set(""); t_reason_var.set("")
                    self.show_feedback()
                except Exception as e: messagebox.showerror("Error", str(e))
            else: messagebox.showwarning("Warning", "Fill both fields!")

        ctk.CTkButton(mock_frame, text="Add", width=80, command=save_mock_feedback, fg_color=SUCCESS).pack(side="right", padx=10)

        # Displaying stored feedback
        try:
            conn = mysql.connector.connect(**self.db_config)
            c = conn.cursor()
            c.execute("SELECT id, teacher_name, reason, sentiment, timestamp FROM teacher_feedback ORDER BY timestamp DESC")
            feedbacks = c.fetchall()
            conn.close()

            if not feedbacks:
                ctk.CTkLabel(scroll, text="No feedback records yet.", font=("Inter", 16), text_color=TEXT_PALE).pack(pady=40)
                return

            for f_id, name, reason, sentiment, ts in feedbacks:
                s_color = DANGER if sentiment in ["Negative", "Urgent"] else SUCCESS if sentiment == "Positive" else TEXT_PALE
                row = ctk.CTkFrame(scroll, fg_color=CARD_INNER, corner_radius=12, border_width=1, border_color=BORDER)
                row.pack(fill="x", pady=5, padx=10)
                
                time_str = ts.strftime("%Y-%m-%d %H:%M")
                text_content = f"👤 {name} ({time_str}) | Sentiment: {sentiment}\n📝 {reason}"
                ctk.CTkLabel(row, text=text_content, font=("Inter", 14), justify="left", wraplength=700).pack(side="left", padx=20, pady=15)
                
                # Visual indicator for sentiment
                ctk.CTkFrame(row, width=10, height=40, fg_color=s_color).pack(side="left", padx=5)
                
                # Agentic AI Reply Button
                ctk.CTkButton(row, text="🤖 AI Reply", width=100, height=35, fg_color=ACCENT,
                              command=lambda n=name, r=reason: self.generate_agentic_reply(n, r)).pack(side="right", padx=10)

                ctk.CTkButton(row, text="🗑️", width=40, height=35, fg_color="transparent", text_color=DANGER, 
                              command=lambda id=f_id: self.delete_feedback(id)).pack(side="right", padx=10)
        except Exception as e: print(f"Feedback Load Error: {e}")

    def generate_agentic_reply(self, teacher_name, reason):
        """AI drafts a professional reply based on the teacher's feedback and current timetable context."""
        dialog = ctk.CTkToplevel(self)
        dialog.title(f"Agentic AI Reply for {teacher_name}")
        dialog.geometry("600x500")
        dialog.after(10, dialog.lift)

        ctk.CTkLabel(dialog, text=f"Drafting reply for {teacher_name}...", font=("Inter", 16, "bold")).pack(pady=15)
        reply_box = ctk.CTkTextbox(dialog, height=300, font=("Inter", 13))
        reply_box.pack(fill="both", expand=True, padx=20, pady=10)
        
        def draft_task():
            prompt = (f"Teacher {teacher_name} provided feedback: '{reason}'. "
                      "Draft a professional, helpful, and concise response to address their concern about the schedule. "
                      "Respond in the same language they used (Hindi/English/Hinglish).")
            response = self.ai.ask(prompt, self.data)
            # Remove commands if AI accidentally adds them
            clean_reply = response.split("---COMMANDS---")[0].strip()
            self.after(0, lambda: reply_box.insert("1.0", clean_reply))

        threading.Thread(target=draft_task, daemon=True).start()

        btn_frame = ctk.CTkFrame(dialog, fg_color="transparent")
        btn_frame.pack(pady=20)
        
        ctk.CTkButton(btn_frame, text="Copy to Clipboard", command=lambda: [self.clipboard_clear(), self.clipboard_append(reply_box.get("1.0", "end")), messagebox.showinfo("Copied", "Draft copied!")]).pack(side="left", padx=10)
        ctk.CTkButton(btn_frame, text="📧 Send Email", fg_color="#8B5CF6", 
                      command=lambda: self.send_reply_email_task(teacher_name, reply_box.get("1.0", "end"))).pack(side="left", padx=10)
        ctk.CTkButton(btn_frame, text="Close", fg_color="#475569", command=dialog.destroy).pack(side="left", padx=10)

    def send_reply_email_task(self, teacher_name, reply_text):
        """Sends the AI-generated reply to the teacher via email."""
        teacher_info = self.data["teacher_details"].get(teacher_name)
        if not teacher_info or not teacher_info.get("email"):
            messagebox.showerror("Error", f"No email found for {teacher_name}. Please update Teacher Details.")
            return

        recipient = teacher_info["email"].strip()
        reply_text = reply_text.strip()
        
        if not reply_text:
            messagebox.showwarning("Warning", "Cannot send an empty reply.")
            return

        # Get SMTP credentials from Database
        user, pwd = "", ""
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_user'")
            r = c.fetchone(); user = r[0] if r else ""
            c.execute("SELECT meta_value FROM metadata WHERE meta_key='smtp_pass'")
            r = c.fetchone(); pwd = r[0] if r else ""
            conn.close()
        except: pass

        if not user or not pwd:
            messagebox.showwarning("Setup Required", "Please configure Email Settings (⚙️) first.")
            return

        def send_action():
            try:
                server = smtplib.SMTP("smtp.gmail.com", 587)
                server.starttls()
                server.login(user, pwd)
                
                msg = MIMEMultipart()
                msg['From'] = user
                msg['To'] = recipient
                msg['Subject'] = f"Regarding your Schedule Feedback"
                
                msg.attach(MIMEText(reply_text, 'plain'))
                server.send_message(msg)
                server.quit()
                self.after(0, lambda: messagebox.showinfo("Success", f"Reply sent successfully to {teacher_name}!"))
            except Exception as e:
                self.after(0, lambda: messagebox.showerror("Email Error", f"Failed to send email: {str(e)}"))

        threading.Thread(target=send_action, daemon=True).start()

    def delete_feedback(self, f_id):
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("DELETE FROM teacher_feedback WHERE id = %s", (f_id,))
            conn.commit(); conn.close(); self.refresh_feedback_ui(); print("accept")
        except Exception as e: messagebox.showerror("Error", str(e))

    def delete_all_feedback(self):
        if not messagebox.askyesno("Confirm", "Are you sure you want to delete ALL feedback records?"): return
        try:
            conn = mysql.connector.connect(**self.db_config); c = conn.cursor()
            c.execute("DELETE FROM teacher_feedback")
            conn.commit(); conn.close()
            self.refresh_feedback_ui()
            print("accept")
        except Exception as e: messagebox.showerror("Error", str(e))

if __name__ == "__main__":
    app = TimetableApp()
    app.mainloop()
