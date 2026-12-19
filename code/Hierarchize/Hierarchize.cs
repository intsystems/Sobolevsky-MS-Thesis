using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

internal static class Hierarchize {
    [STAThread]
    private static void Main() {
        string folder = AppDomain.CurrentDomain.BaseDirectory;
        string python = Path.Combine(folder, @".venv-editor\Scripts\pythonw.exe");
        try {
            Process.Start(new ProcessStartInfo(python, "outline_editor.py") {
                WorkingDirectory = folder, UseShellExecute = false
            });
        } catch (Exception ex) {
            MessageBox.Show("Could not start the editor. Keep this launcher beside outline_editor.py and the .venv-editor environment.\n\n" + ex.Message, "Hierarchize");
        }
    }
}
