"""
JARVIS-Core LLM - ChatGPT-like chat GUI
Uses tkinter (Python standard library only).
"""
import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox, filedialog

# Import model components (no external packages)
from checkpoint import load_checkpoint
from model import GPTModel
from infer import generate, FOOTER


class ChatGUI:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("JARVIS-Core LLM")
        self.root.geometry("800x600")
        self.root.minsize(500, 400)
        self.root.configure(bg="#343541")
        # Model state
        self.model = None
        self.char_to_id = None
        self.id_to_char = None
        self.config = None
        self.conversation_ids: list[int] = []
        self.generating = False
        self.response_queue: queue.Queue = queue.Queue()
        self.ckpt_path = "checkpoints/best.json"
        self.temp = 0.8
        self.top_k = 40
        self.max_tokens = 30  # Pure CPU is slow; use 30–50 for reasonable wait
        self._setup_ui()
        self._load_model()
        self.root.after(100, self._check_response_queue)

    def _setup_ui(self):
        # Main container
        main = tk.Frame(self.root, bg="#343541", padx=12, pady=12)
        main.pack(fill=tk.BOTH, expand=True)
        # Chat area
        chat_frame = tk.Frame(main, bg="#343541")
        chat_frame.pack(fill=tk.BOTH, expand=True)
        self.chat = scrolledtext.ScrolledText(
            chat_frame,
            wrap=tk.WORD,
            font=("Segoe UI", 11),
            bg="#343541",
            fg="#ececf1",
            insertbackground="#ececf1",
            relief=tk.FLAT,
            padx=12,
            pady=8,
        )
        self.chat.pack(fill=tk.BOTH, expand=True)
        self.chat.configure(state=tk.DISABLED)
        self.chat.tag_configure("user", foreground="#ececf1", lmargin1=80, lmargin2=20, rmargin=20)
        self.chat.tag_configure("assistant", foreground="#d1d5db", lmargin1=20, lmargin2=80, rmargin=80)
        self.chat.tag_configure("user_bg", background="#565869")
        self.chat.tag_configure("assistant_bg", background="#444654")
        self.chat.tag_configure("system", foreground="#9ca3af", font=("Segoe UI", 10))
        # Input area
        input_frame = tk.Frame(main, bg="#40414f", relief=tk.FLAT)
        input_frame.pack(fill=tk.X, pady=(8, 0))
        self.input_box = tk.Text(
            input_frame,
            height=3,
            wrap=tk.WORD,
            font=("Segoe UI", 11),
            bg="#40414f",
            fg="#ececf1",
            insertbackground="#ececf1",
            relief=tk.FLAT,
            padx=12,
            pady=10,
        )
        self.input_box.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=8, pady=8)
        self.input_box.bind("<Return>", self._on_return)
        self.input_box.bind("<Shift-Return>", lambda e: None)
        send_btn = tk.Button(
            input_frame,
            text="Send",
            font=("Segoe UI", 10),
            bg="#10a37f",
            fg="white",
            activebackground="#0d8c6d",
            activeforeground="white",
            relief=tk.FLAT,
            padx=16,
            pady=8,
            cursor="hand2",
            command=self._send,
        )
        send_btn.pack(side=tk.RIGHT, padx=(0, 12), pady=8)
        # Status bar
        status_frame = tk.Frame(main, bg="#343541")
        status_frame.pack(fill=tk.X, pady=(4, 0))
        self.status = tk.Label(
            status_frame,
            text="Loading model...",
            font=("Segoe UI", 9),
            fg="#9ca3af",
            bg="#343541",
        )
        self.status.pack(side=tk.LEFT)
        settings_btn = tk.Button(
            status_frame,
            text="Settings",
            font=("Segoe UI", 9),
            bg="#565869",
            fg="#ececf1",
            relief=tk.FLAT,
            padx=8,
            pady=2,
            cursor="hand2",
            command=self._show_settings,
        )
        settings_btn.pack(side=tk.RIGHT)

    def _load_model(self):
        if not os.path.exists(self.ckpt_path):
            self._append_system(f"Checkpoint not found: {self.ckpt_path}\nTrain with: python train.py")
            self.status.config(text="No checkpoint loaded")
            return
        try:
            model_params, _, self.char_to_id, self.id_to_char, self.config = load_checkpoint(
                self.ckpt_path
            )
            self.model = GPTModel(
                vocab_size=self.config["vocab_size"],
                block_size=self.config["block_size"],
                n_layer=self.config["n_layer"],
                n_head=self.config["n_head"],
                n_embd=self.config["n_embd"],
            )
            self.model.params = model_params
            self.conversation_ids = []
            self._append_system(f"Model loaded from {self.ckpt_path}")
            self.status.config(text=f"Ready | {self.ckpt_path}")
        except Exception as e:
            self._append_system(f"Error loading model: {e}")
            self.status.config(text="Load failed")

    def _append_system(self, msg: str):
        self.chat.configure(state=tk.NORMAL)
        self.chat.insert(tk.END, msg + "\n", "system")
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def _append_message(self, role: str, text: str):
        self.chat.configure(state=tk.NORMAL)
        tag = "user" if role == "user" else "assistant"
        self.chat.insert(tk.END, text + "\n\n", tag)
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def _on_return(self, event):
        if event.state & 0x1:
            return None
        self._send()
        return "break"

    def _send(self):
        text = self.input_box.get("1.0", tk.END).strip()
        if not text or self.generating or self.model is None:
            return
        self.input_box.delete("1.0", tk.END)
        self._append_message("user", text)
        self.chat.configure(state=tk.NORMAL)
        self.thinking_start = self.chat.index(tk.END)
        self.chat.insert(
            tk.END,
            "Generating... (pure CPU: ~1–2 min for 30 tokens; please wait)\n\n",
            "assistant",
        )
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)
        self.generating = True
        self.status.config(text="Generating...")
        thread = threading.Thread(
            target=self._generate_response,
            args=(text,),
            daemon=True,
        )
        thread.start()

    def _generate_response(self, prompt: str):
        try:
            input_ids = [self.char_to_id[c] for c in prompt if c in self.char_to_id]
            if not input_ids:
                input_ids = [0]
            out = generate(
                self.model,
                input_ids,
                max_new_tokens=self.max_tokens,
                char_to_id=self.char_to_id,
                id_to_char=self.id_to_char,
                temperature=self.temp,
                top_k=self.top_k,
                greedy=False,
            )
            response = out + FOOTER
        except Exception as e:
            import traceback
            response = f"Error: {e}\n{traceback.format_exc()}"
        self.response_queue.put(response)

    def _check_response_queue(self):
        try:
            while True:
                response = self.response_queue.get_nowait()
                try:
                    self._finish_response(response)
                except Exception as e:
                    self._append_system(f"Error displaying response: {e}")
                    self.generating = False
                    self.status.config(text=f"Ready | {self.ckpt_path}")
        except queue.Empty:
            pass
        if self.root.winfo_exists():
            self.root.after(100, self._check_response_queue)

    def _finish_response(self, response: str):
        self.generating = False
        self.status.config(text=f"Ready | {self.ckpt_path}")
        self.chat.configure(state=tk.NORMAL)
        start = getattr(self, "thinking_start", "1.0")
        self.chat.delete(start, tk.END)
        self.chat.insert(tk.END, response + "\n\n", "assistant")
        self.chat.configure(state=tk.DISABLED)
        self.chat.see(tk.END)

    def _show_settings(self):
        win = tk.Toplevel(self.root)
        win.title("Settings")
        win.geometry("400x280")
        win.configure(bg="#343541")
        win.transient(self.root)
        f = tk.Frame(win, bg="#343541", padx=16, pady=16)
        f.pack(fill=tk.BOTH, expand=True)
        tk.Label(f, text="Checkpoint:", font=("Segoe UI", 10), fg="#ececf1", bg="#343541").grid(
            row=0, column=0, sticky=tk.W, pady=4
        )
        ckpt_var = tk.StringVar(value=self.ckpt_path)
        ckpt_entry = tk.Entry(f, textvariable=ckpt_var, width=40, font=("Segoe UI", 10), bg="#40414f", fg="#ececf1")
        ckpt_entry.grid(row=0, column=1, padx=8, pady=4)
        def browse():
            p = filedialog.askopenfilename(filetypes=[("JSON", "*.json")], initialdir="checkpoints")
            if p:
                ckpt_var.set(p)
        tk.Button(f, text="Browse", command=browse, bg="#565869", fg="#ececf1", relief=tk.FLAT, padx=8).grid(row=0, column=2, pady=4)
        tk.Label(f, text="Temperature:", font=("Segoe UI", 10), fg="#ececf1", bg="#343541").grid(row=1, column=0, sticky=tk.W, pady=4)
        temp_var = tk.DoubleVar(value=self.temp)
        tk.Scale(f, from_=0.1, to=2.0, resolution=0.1, variable=temp_var, orient=tk.HORIZONTAL, length=200, bg="#343541", fg="#ececf1").grid(row=1, column=1, columnspan=2, padx=8, pady=4)
        tk.Label(f, text="Top-K:", font=("Segoe UI", 10), fg="#ececf1", bg="#343541").grid(row=2, column=0, sticky=tk.W, pady=4)
        topk_entry = tk.Entry(f, width=12, font=("Segoe UI", 10), bg="#40414f", fg="#ececf1")
        topk_entry.insert(0, str(self.top_k))
        topk_entry.grid(row=2, column=1, sticky=tk.W, padx=8, pady=4)
        tk.Label(f, text="Max tokens:", font=("Segoe UI", 10), fg="#ececf1", bg="#343541").grid(row=3, column=0, sticky=tk.W, pady=4)
        max_entry = tk.Entry(f, width=12, font=("Segoe UI", 10), bg="#40414f", fg="#ececf1")
        max_entry.insert(0, str(self.max_tokens))
        max_entry.grid(row=3, column=1, sticky=tk.W, padx=8, pady=4)
        def save():
            self.ckpt_path = ckpt_var.get()
            self.temp = temp_var.get()
            try:
                self.top_k = int(topk_entry.get())
            except ValueError:
                pass
            try:
                self.max_tokens = int(max_entry.get())
            except ValueError:
                pass
            if os.path.exists(self.ckpt_path):
                self._load_model()
            win.destroy()
        tk.Button(f, text="Save", command=save, bg="#10a37f", fg="white", relief=tk.FLAT, padx=16, pady=6).grid(row=4, column=1, columnspan=2, pady=16)

    def run(self):
        self.root.mainloop()


def main():
    try:
        app = ChatGUI()
        app.root.protocol("WM_DELETE_WINDOW", app.root.quit)
        app.run()
    except Exception as e:
        import traceback
        print("Error:", e)
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
