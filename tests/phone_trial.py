"""Exercise the trial wrapper without loading a model or changing phone sensors."""
import fcntl
from pathlib import Path
import sys
import tempfile
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools'))
from phone_trial import run

class Trial(unittest.TestCase):
    def setUp(self):
        folder=tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root=Path(folder.name)
        self.sensor=root/'temp'
        self.sensor.write_text('38500')
        self.lock=root/'lock'
        self.log=root/'run.csv'

    def trial(self,code='pass'):
        return run([sys.executable,'-c',code,str(self.sensor)],self.lock,self.log,self.sensor,41,46,0.02)

    def test_hot_start(self):
        self.sensor.write_text('42000')
        with self.assertRaisesRegex(RuntimeError,'skipped'):
            self.trial()
        self.assertFalse(self.log.exists())

    def test_locked(self):
        with self.lock.open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            with self.assertRaisesRegex(RuntimeError,'another phone trial'):
                self.trial()

    def test_status_and_existing_log(self):
        self.assertEqual(self.trial('raise SystemExit(7)'),7)
        with self.assertRaises(FileExistsError):
            self.trial()

    def test_stop_and_release(self):
        with self.assertRaisesRegex(RuntimeError,'discard timing'):
            self.trial("import pathlib,sys,time; pathlib.Path(sys.argv[1]).write_text('47100'); time.sleep(10)")
        self.assertIn('47.100',self.log.read_text())
        self.sensor.write_text('39000')
        self.log.unlink()
        self.assertEqual(self.trial(),0)

if __name__=='__main__':
    unittest.main()
