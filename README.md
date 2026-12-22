# ⚡ AI Scheduler Pro: Next-Gen Enterprise Timetable ERP

An advanced, AI-powered Educational Scheduling and Resource Management System that automates complex timetable generation. Moving away from traditional rule-based logic, this project integrates Deep Learning for pattern optimization, Natural Language Processing for voice/text commands, an SQL backend, and automated communication channels.

---

## 🚀 Key Features 

### 🧠 Core AI & Optimization Engine
* **AI Analytics (Predictive Scheduling):** Analyzes historical patterns from the last 10 schedules using Deep Learning to generate a conflict-free draft that minimizes stress and maximizes resource utility.
* **Intelligent Constraint Solver:** Enforces hard constraints (no double-bookings, strict lab room tags, automatic floor routing) and soft constraints (teacher workload optimization to prevent burnout).

### 💬 Natural Language & Smart Interface
* **AI Chatbot with Voice Recognition:** Allows administrators to update, modify, or query schedules hands-free using natural language voice commands.
* **Dynamic Theme Toggle:** Modern, responsive UI built natively with dark and light mode support.

### 📞 Automated Communication Loop
* **Omnichannel Notifications:** Automatically dispatches newly generated schedules to teachers via **Email (SMTP)** and **WhatsApp**.
* **AI Auto-Responder:** If a teacher replies to a notification (e.g., marking themselves absent), the AI parser reads the message, triggers the auto-substitution engine, updates the database, and alerts the admin.

### 📊 Enterprise Administration
* **Admin Authentication:** Secure access control for managing institution-wide data.
* **Workload & Availability Analytics:** Live interactive visual tracking dashboards for teacher hours and classroom vacancy.
* **Multi-Format Export:** Instant single-click exports to beautifully formatted **PDF** and structured **Excel (XLSX)** sheets.

---

## 🛠️ Tech Stack

| Layer | Technology Used |
| :--- | :--- |
| **Frontend (GUI)** | Python, CustomTkinter (Modern Responsive UI) |
| **Database** | SQL (SQLite / PostgreSQL) for ACID compliance and relational integrity |
| **LLM & NLP Engine** | Google Gemini API / Llama via Groq (Natural Language Parsing) |
| **ML/DL Analytics** | Scikit-Learn / TensorFlow (Historical Pattern Recognition) |
| **Communications** | Twilio API (WhatsApp Integration) & SMTP (Email Automation) |
| **Reporting** | Pandas (Excel Engine) & FPDF (PDF Generation) |

---


   git clone [https://github.com/your-username/ai-scheduler-pro.git](https://github.com/your-username/ai-scheduler-pro.git)
   cd ai-scheduler-pro
