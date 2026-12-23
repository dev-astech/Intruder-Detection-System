import customtkinter as ctk
import subprocess
import threading
import sys
import os

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

class IntruderGUI(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("Intruder System Control Panel")
        self.geometry("500x400")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(5, weight=1)

        # Title Label
        self.title_label = ctk.CTkLabel(self, text="Intruder Tracking System", font=ctk.CTkFont(size=24, weight="bold"))
        self.title_label.grid(row=0, column=0, padx=20, pady=(20, 10))

        # --- Dataset Section ---
        self.dataset_frame = ctk.CTkFrame(self)
        self.dataset_frame.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.dataset_frame.grid_columnconfigure(1, weight=1)

        self.name_label = ctk.CTkLabel(self.dataset_frame, text="Person Name:")
        self.name_label.grid(row=0, column=0, padx=10, pady=10)

        self.name_entry = ctk.CTkEntry(self.dataset_frame, placeholder_text="e.g. John Doe")
        self.name_entry.grid(row=0, column=1, padx=(0, 10), pady=10, sticky="ew")

        self.capture_btn = ctk.CTkButton(self.dataset_frame, text="Capture Dataset", command=self.capture_dataset)
        self.capture_btn.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 10), sticky="ew")

        # --- Training Section ---
        self.train_btn = ctk.CTkButton(self, text="Generate Embeddings (Train)", command=self.train_model, fg_color="#F39C12", hover_color="#D68910")
        self.train_btn.grid(row=2, column=0, padx=20, pady=10, sticky="ew")

        # --- Tracking Section ---
        self.run_btn = ctk.CTkButton(self, text="Run Intruder Tracker", command=self.run_tracker, fg_color="#27AE60", hover_color="#229954", height=40)
        self.run_btn.grid(row=3, column=0, padx=20, pady=20, sticky="ew")

        # Status Label
        self.status_label = ctk.CTkLabel(self, text="Status: Ready", text_color="gray")
        self.status_label.grid(row=4, column=0, padx=20, pady=10)

    def run_command(self, cmd, success_msg):
        self.status_label.configure(text=f"Status: Running '{cmd[1]}'...")
        self.update()

        def task():
            try:
                # Use subprocess to run the command
                process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                stdout, stderr = process.communicate()

                if process.returncode == 0:
                    self.status_label.configure(text=f"Status: {success_msg}")
                else:
                    self.status_label.configure(text=f"Status: Error running {cmd[1]}")
                    print(f"Error from {cmd[1]}:\n{stderr.decode()}")
            except Exception as e:
                self.status_label.configure(text=f"Status: Exception occurred")
                print(e)

        threading.Thread(target=task, daemon=True).start()

    def capture_dataset(self):
        name = self.name_entry.get().strip()
        if not name:
            self.status_label.configure(text="Status: Please enter a name first!")
            return
        
        # Run create_dataset.py with name argument
        cmd = [sys.executable, "create_dataset.py", name]
        self.run_command(cmd, f"Dataset for {name} captured!")

    def train_model(self):
        cmd = [sys.executable, "train_faces.py"]
        self.run_command(cmd, "Embeddings generated successfully!")

    def run_tracker(self):
        cmd = [sys.executable, "main.py"]
        self.run_command(cmd, "Tracker closed.")

if __name__ == "__main__":
    app = IntruderGUI()
    app.mainloop()
