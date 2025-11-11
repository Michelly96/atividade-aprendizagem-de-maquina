import tkinter as tk
from tkinter import messagebox

# -----------------------------------------
# Implementação da Árvore B (com remoção completa)
# -----------------------------------------
class BTreeNode:
    def __init__(self, t, leaf=False):
        self.t = t
        self.leaf = leaf
        self.keys = []
        self.children = []

class BTree:
    def __init__(self, t):
        self.root = BTreeNode(t, True)
        self.t = t

    def insert(self, key):
        root = self.root
        if len(root.keys) == (2 * self.t) - 1:
            new_root = BTreeNode(self.t, False)
            new_root.children.insert(0, root)
            self.split_child(new_root, 0)
            self.insert_non_full(new_root, key)
            self.root = new_root
        else:
            self.insert_non_full(root, key)

    def insert_non_full(self, node, key):
        i = len(node.keys) - 1
        if node.leaf:
            node.keys.append(0)
            while i >= 0 and key < node.keys[i]:
                node.keys[i + 1] = node.keys[i]
                i -= 1
            node.keys[i + 1] = key
        else:
            while i >= 0 and key < node.keys[i]:
                i -= 1
            i += 1
            if len(node.children[i].keys) == (2 * self.t) - 1:
                self.split_child(node, i)
                if key > node.keys[i]:
                    i += 1
            self.insert_non_full(node.children[i], key)

    def split_child(self, parent, i):
        t = self.t
        y = parent.children[i]
        z = BTreeNode(t, y.leaf)

        mid_key = y.keys[t - 1]
        z.keys = y.keys[t:]
        y.keys = y.keys[:t - 1]

        if not y.leaf:
            z.children = y.children[t:]
            y.children = y.children[:t]

        parent.children.insert(i + 1, z)
        parent.keys.insert(i, mid_key)

    # ------------------- Remoção completa -------------------
    def remove_key(self, key):
        if not self.root:
            return False
        self._remove(self.root, key)
        if len(self.root.keys) == 0 and not self.root.leaf:
            self.root = self.root.children[0]
        return True

    def _remove(self, node, key):
        t = self.t
        if key in node.keys:
            idx = node.keys.index(key)
            if node.leaf:
                node.keys.pop(idx)
            else:
                if len(node.children[idx].keys) >= t:
                    pred = self.get_pred(node, idx)
                    node.keys[idx] = pred
                    self._remove(node.children[idx], pred)
                elif len(node.children[idx + 1].keys) >= t:
                    succ = self.get_succ(node, idx)
                    node.keys[idx] = succ
                    self._remove(node.children[idx + 1], succ)
                else:
                    self.merge(node, idx)
                    self._remove(node.children[idx], key)
        else:
            if node.leaf:
                return  # chave não encontrada
            i = 0
            while i < len(node.keys) and key > node.keys[i]:
                i += 1
            if len(node.children[i].keys) < t:
                self.fill(node, i)
            if i > len(node.keys):
                self._remove(node.children[i - 1], key)
            else:
                self._remove(node.children[i], key)

    def get_pred(self, node, idx):
        cur = node.children[idx]
        while not cur.leaf:
            cur = cur.children[-1]
        return cur.keys[-1]

    def get_succ(self, node, idx):
        cur = node.children[idx + 1]
        while not cur.leaf:
            cur = cur.children[0]
        return cur.keys[0]

    def merge(self, node, idx):
        child = node.children[idx]
        sibling = node.children[idx + 1]
        t = self.t

        child.keys.append(node.keys[idx])
        child.keys.extend(sibling.keys)

        if not child.leaf:
            child.children.extend(sibling.children)

        node.keys.pop(idx)
        node.children.pop(idx + 1)

    def fill(self, node, idx):
        t = self.t
        if idx > 0 and len(node.children[idx - 1].keys) >= t:
            self.borrow_from_prev(node, idx)
        elif idx < len(node.children) - 1 and len(node.children[idx + 1].keys) >= t:
            self.borrow_from_next(node, idx)
        else:
            if idx < len(node.children) - 1:
                self.merge(node, idx)
            else:
                self.merge(node, idx - 1)

    def borrow_from_prev(self, node, idx):
        child = node.children[idx]
        sibling = node.children[idx - 1]

        child.keys.insert(0, node.keys[idx - 1])
        node.keys[idx - 1] = sibling.keys.pop()
        if not sibling.leaf:
            child.children.insert(0, sibling.children.pop())

    def borrow_from_next(self, node, idx):
        child = node.children[idx]
        sibling = node.children[idx + 1]

        child.keys.append(node.keys[idx])
        node.keys[idx] = sibling.keys.pop(0)
        if not sibling.leaf:
            child.children.append(sibling.children.pop(0))

# -----------------------------------------
# Interface gráfica
# -----------------------------------------
class BTreeApp:
    def __init__(self, master):
        self.master = master
        self.master.title("Árvore B Interativa")
        self.master.geometry("950x650")
        self.master.config(bg="#e3f2fd")

        self.btree = BTree(t=3)
        self.history = []

        top_frame = tk.Frame(master, bg="#e3f2fd")
        top_frame.pack(pady=10)
        tk.Label(top_frame, text="Valor:", bg="#e3f2fd", font=("Arial", 12)).grid(row=0, column=0)
        self.entry = tk.Entry(top_frame, font=("Arial", 12), width=10)
        self.entry.grid(row=0, column=1, padx=5)
        tk.Button(top_frame, text="Inserir", command=self.insert_value, bg="#4caf50", fg="white", width=10).grid(row=0, column=2, padx=5)
        tk.Button(top_frame, text="Excluir", command=self.delete_value, bg="#f44336", fg="white", width=10).grid(row=0, column=3, padx=5)
        tk.Button(top_frame, text="Limpar Histórico", command=self.clear_history, bg="#2196f3", fg="white", width=15).grid(row=0, column=4, padx=5)

        tk.Label(master, text="Histórico:", bg="#e3f2fd", font=("Arial", 12, "bold")).pack()
        self.history_box = tk.Text(master, height=6, width=80, font=("Courier", 10))
        self.history_box.pack()

        tk.Label(master, text="Visualização da Árvore B:", bg="#e3f2fd", font=("Arial", 12, "bold")).pack(pady=5)
        self.canvas = tk.Canvas(master, bg="white", width=900, height=350)
        self.canvas.pack(pady=10)

        self.update_display()

    def insert_value(self):
        try:
            value = int(self.entry.get())
            self.btree.insert(value)
            self.history.append(f"Inserido: {value}")
            self.update_display()
            self.entry.delete(0, tk.END)
        except ValueError:
            messagebox.showwarning("Entrada inválida", "Digite um número inteiro.")

    def delete_value(self):
        try:
            value = int(self.entry.get())
            self.btree.remove_key(value)
            self.history.append(f"Removido: {value}")
            self.update_display()
            self.entry.delete(0, tk.END)
        except ValueError:
            messagebox.showwarning("Entrada inválida", "Digite um número inteiro.")

    def clear_history(self):
        self.history.clear()
        self.update_display()

    def update_display(self):
        self.history_box.delete(1.0, tk.END)
        for item in self.history:
            self.history_box.insert(tk.END, item + "\n")
        self.canvas.delete("all")
        self.draw_tree(self.btree.root, 450, 50, 250)

    def draw_tree(self, node, x, y, x_offset):
        if not node:
            return
        box_width = 40 * len(node.keys)
        box_height = 30
        x0 = x - box_width / 2
        x1 = x + box_width / 2

        self.canvas.create_rectangle(x0, y, x1, y + box_height, fill="#bbdefb", outline="#1565c0", width=2)
        for i, key in enumerate(node.keys):
            self.canvas.create_text(x0 + 20 + i * 40, y + 15, text=str(key), font=("Arial", 11, "bold"))

        if not node.leaf:
            step = (x_offset * 2) / max(len(node.children), 1)
            start_x = x - x_offset + step / 2
            for i, child in enumerate(node.children):
                child_x = start_x + i * step
                child_y = y + 80
                self.canvas.create_line(x, y + box_height, child_x, child_y, fill="black")
                self.draw_tree(child, child_x, child_y, x_offset / 2)

# -----------------------------------------
# Execução
# -----------------------------------------
if __name__ == "__main__":
    root = tk.Tk()
    app = BTreeApp(root)
    root.mainloop()
 
 