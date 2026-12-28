// Windows 本地桌面入口。仅将界面资源映射到内置浏览器，不监听端口。
using System;
using System.IO;
using System.Text;
using System.Globalization;
using System.Drawing;
using System.Windows.Forms;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using System.Runtime.InteropServices;
using Microsoft.Web.WebView2.Core;
using Microsoft.Web.WebView2.WinForms;

namespace FlightLab {
    sealed class Studio : Form {
        const string Origin="https://app.flightlab.local/";
        readonly WebView2 browser=new WebView2();
        readonly string root=AppDomain.CurrentDomain.BaseDirectory;
        string target, last, current;
        string openFile;
        bool busy, dirty, stopping;
        Process renderer;
        RecordedFrames playback;
        static JavaScriptSerializer Json(){
            return new JavaScriptSerializer { MaxJsonLength=536870912, RecursionLimit=64 };
        }
        static string Stamp(){
            return DateTimeOffset.UtcNow.ToOffset(TimeSpan.FromHours(8)).ToString("yyyyMMdd_HHmmss_fff", CultureInfo.InvariantCulture);
        }
        static string TextOf(Dictionary<string,object> d,string key){
            object v;
            if(!d.TryGetValue(key,out v)||v==null)throw new InvalidDataException("消息中缺少 "+key);
            return Convert.ToString(v,CultureInfo.InvariantCulture);
        }
        static string SafeName(string s){
            var bad=Path.GetInvalidFileNameChars();
            var t=new string(s.Select(c=>Array.IndexOf(bad,c)>=0?'_':c).Take(64).ToArray()).Trim(' ','.');
            if(t.Length==0)throw new ArgumentException("请先填写项目名称");
            return t;
        }
        public Studio(string[] args){
            Text="飞行工坊  ·  飞机运动测量";
            StartPosition=FormStartPosition.CenterScreen;
            Icon=Icon.ExtractAssociatedIcon(Application.ExecutablePath);
            BackColor=Color.FromArgb(238,242,248);
            MinimumSize=new Size(900,620);
            ClientSize=new Size(1480,920);
            WindowState=FormWindowState.Maximized;
            target=Path.Combine(root,"生成结果");
            if(args.Length==1&&Path.GetExtension(args[0]).Equals(".fls",StringComparison.OrdinalIgnoreCase))
                openFile=Path.GetFullPath(args[0]);
            browser.Dock=DockStyle.Fill;
            Controls.Add(browser);
            Shown+=async delegate {await StartStudio();};
            FormClosing+=OnClosingStudio;
        }
        async Task StartStudio(){
            try {
                string ui=Path.Combine(root,"界面");
                if(!File.Exists(Path.Combine(ui,"index.html")))throw new FileNotFoundException("缺少界面文件，请打开完整的软件目录。");
                var env=await CoreWebView2Environment.CreateAsync(null,Path.Combine(root,"工作缓存","WebView"),new CoreWebView2EnvironmentOptions("--disable-background-networking"));
                await browser.EnsureCoreWebView2Async(env);
                var web=browser.CoreWebView2;
                web.Settings.AreDefaultContextMenusEnabled=false;
                web.Settings.AreDevToolsEnabled=false;
                web.Settings.IsStatusBarEnabled=false;
                web.Settings.IsZoomControlEnabled=false;
                web.Settings.IsWebMessageEnabled=true;
                web.Settings.IsBuiltInErrorPageEnabled=false;
                web.SetVirtualHostNameToFolderMapping("app.flightlab.local",ui,CoreWebView2HostResourceAccessKind.Deny);
                web.NavigationStarting+=(s,e)=>{if(!e.Uri.StartsWith(Origin,StringComparison.Ordinal))e.Cancel=true;};
                web.NewWindowRequested+=(s,e)=>{e.Handled=true;};
                web.PermissionRequested+=(s,e)=>{e.State=CoreWebView2PermissionState.Deny;};
                web.AddWebResourceRequestedFilter(RecordedFrames.RequestFilter,CoreWebView2WebResourceContext.Image,CoreWebView2WebResourceRequestSourceKinds.All);
                web.WebResourceRequested+=(s,e)=>RecordedFrames.Serve(playback,web,e);
                web.WebMessageReceived+=HandleMessage;
                web.ProcessFailed+=(s,e)=>{
                    if(e.ProcessFailedKind==CoreWebView2ProcessFailedKind.RenderProcessExited)
                        MessageBox.Show(this,"界面进程已退出。请重新打开保存的工程。","飞行工坊",MessageBoxButtons.OK,MessageBoxIcon.Error);
                };
                web.Navigate(Origin+"index.html");
            } catch(Exception e){
                MessageBox.Show(this,"启动失败，请检查 WebView2 运行时和软件目录。\n"+e.Message,"飞行工坊",MessageBoxButtons.OK,MessageBoxIcon.Error);
                Close();
            }
        }
        void Send(object value){
            if(!IsDisposed&&browser.CoreWebView2!=null)browser.CoreWebView2.PostWebMessageAsJson(Json().Serialize(value));
        }
        void SendFromWorker(object value){
            if(!IsDisposed)BeginInvoke(new Action(()=>Send(value)));
        }
        void Problem(string message){Send(new {type="error",message=message});}
        void OnClosingStudio(object sender,FormClosingEventArgs e){
            if(busy){
                e.Cancel=true;
                MessageBox.Show(this,"成像任务仍在运行，请等待完成或在窗口中停止本次生成。","飞行工坊");
            }else if(dirty&&MessageBox.Show(this,"项目有未保存的修改。确定不保存就关闭吗？","关闭项目",MessageBoxButtons.YesNo,MessageBoxIcon.Warning,MessageBoxDefaultButton.Button2)!=DialogResult.Yes)
                e.Cancel=true;
        }
        void Save(Dictionary<string,object> d){
            using(var dialog=new SaveFileDialog()){
                dialog.Title="另存为独立工程";dialog.Filter="飞行工坊工程 (*.fls)|*.fls";
                dialog.DefaultExt="fls";dialog.AddExtension=true;dialog.RestoreDirectory=true;
                dialog.InitialDirectory=Directory.GetParent(root.TrimEnd(Path.DirectorySeparatorChar)).FullName;
                dialog.FileName=SafeName(TextOf(d,"name"))+"_"+Stamp()+".fls";
                if(dialog.ShowDialog(this)!=DialogResult.OK){Send(new {type="saveCanceled"});return;}
                if(File.Exists(dialog.FileName))throw new IOException("同名文件已存在。请使用新的名称，已有版本将保留。");
                byte[] data=Convert.FromBase64String(TextOf(d,"bytes"));
                using(var fp=new FileStream(dialog.FileName,FileMode.CreateNew,FileAccess.Write,FileShare.None)){
                    fp.Write(data,0,data.Length);fp.Flush(true);
                }
                Send(new {type="saved",path=dialog.FileName,rev=d["rev"]});
            }
        }
        void PickFolder(){
            using(var dialog=new FolderBrowserDialog()){
                dialog.Description="选择生成目录。每次采集将另建时间戳子目录。";
                dialog.SelectedPath=Directory.Exists(target)?target:root;
                if(dialog.ShowDialog(this)==DialogResult.OK){
                    target=Path.GetFullPath(dialog.SelectedPath);
                    Send(new {type="folder",path=target});
                }
            }
        }
        void Reveal(string which){
            string path;
            if(which=="target")path=target;
            else{
                if(last==null)throw new IOException("本次窗口尚未完成采集。");
                switch(which) {
                    case "root":path=last;break;
                    case "input":path=Path.Combine(last,"input");break;
                    case "raw":path=Path.Combine(last,"dataset","raw");break;
                    case "truth":path=Path.Combine(last,"dataset","truth");break;
                    case "calibration":path=Path.Combine(last,"dataset","calibration");break;
                    default:throw new InvalidDataException("未知的结果类型");
                }
            }
            if(!Directory.Exists(path))throw new DirectoryNotFoundException("结果文件夹不存在。");
            Process.Start(new ProcessStartInfo{FileName=path,UseShellExecute=true});
        }
        async Task Replay(bool recent){
            string file;
            if(recent){
                if(last==null)throw new InvalidOperationException("本次还没有已完成的采集。");
                file=Path.Combine(last,"dataset","manifest.json");
            }else{
                using(var dialog=new OpenFileDialog()){
                    dialog.Title="选择已完成的采集清单";
                    dialog.Filter="采集清单|manifest.json";
                    dialog.InitialDirectory=Directory.Exists(target)?target:root;
                    dialog.RestoreDirectory=true;
                    if(dialog.ShowDialog(this)!=DialogResult.OK)return;
                    file=dialog.FileName;
                }
            }
            var sequence=await Task.Run(()=>new RecordedFrames(file));
            playback=sequence;
            Send(new {type="recorded",name=sequence.name,views=sequence.views});
        }
        async void HandleMessage(object sender,CoreWebView2WebMessageReceivedEventArgs e){
            if(!e.Source.StartsWith(Origin,StringComparison.Ordinal))return;
            string cmd=null;
            try{
                var d=Json().Deserialize<Dictionary<string,object>>(e.WebMessageAsJson);
                cmd=TextOf(d,"type");
                switch(cmd){
                    case "ready":
                        Send(new {type="folder",path=target});
                        if(openFile!=null){
                            Send(new {type="open",bytes=Convert.ToBase64String(File.ReadAllBytes(openFile))});
                            openFile=null;
                        }
                        return;
                    case "dirty": dirty=Convert.ToBoolean(d["value"]);return;
                    case "save": Save(d);return;
                    case "choose": if(!busy)PickFolder();return;
                    case "show": Reveal(TextOf(d,"which"));return;
                    case "playback": await Replay(Convert.ToBoolean(d["last"]));return;
                    case "releasePlayback": playback=null;return;
                    case "cancel":
                        if(busy&&renderer!=null&&!renderer.HasExited&&MessageBox.Show(this,"停止当前成像？未完成的输出会保留，不能当作完整采集。","停止本次成像",MessageBoxButtons.YesNo,MessageBoxIcon.Warning,MessageBoxDefaultButton.Button2)==DialogResult.Yes){
                            if(renderer!=null&&!renderer.HasExited){stopping=true;renderer.Kill();}
                        }
                        return;
                    case "render":
                    case "preview":
                    case "prepare":
                        if(busy)throw new InvalidOperationException("请等待当前成像任务结束。");
                        busy=true;stopping=false;
                        try{await Run(cmd,d);}finally{busy=false;renderer=null;}
                        return;
                    default:throw new InvalidDataException("未知操作");
                }
            }catch(Exception ex){
                if(cmd=="render"||cmd=="preview"||cmd=="prepare")
                    Send(new {type="renderError",message=ex.Message});
                else Problem(ex.Message);
            }
        }
        internal static string PreviewArguments(Dictionary<string,object> d){
            // 排除空白和参数分隔符。保留原始数字串，让成像器只转换一次。
            string camera=TextOf(d,"cam");
            object raw;
            string time=d.TryGetValue("time",out raw)?raw as string:null;
            if(!System.Text.RegularExpressions.Regex.IsMatch(camera,@"\A[A-Za-z0-9_-]{1,100}\z")
                ||time==null||time.Length>32
                ||!System.Text.RegularExpressions.Regex.IsMatch(time,@"\A-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?\z"))
                throw new ArgumentException("预览参数无效");
            return " --camera="+camera+" --time="+time+" --inline";
        }
        async Task Run(string cmd,Dictionary<string,object> d){
            string exe=Path.Combine(root,"FlightRender","FlightRender.exe");
            if(!File.Exists(exe))throw new FileNotFoundException("缺少 FlightRender 成像器。请保持软件目录完整。");
            byte[] bytes=Convert.FromBase64String(TextOf(d,"bytes"));
            bool preview=cmd=="preview";
            string args=cmd+" --input -";
            if(preview){
                args+=PreviewArguments(d);
                current=null;
            }else{
                Directory.CreateDirectory(target);
                current=Path.Combine(target,(cmd=="render"?"采集_":"场景_")+Stamp());
                if(Directory.Exists(current))throw new IOException("目录已存在，请等一秒后重试。");
                args+=" --out \""+current+"\"";
            }
            var info=new ProcessStartInfo(exe,args){
                WorkingDirectory=Path.GetDirectoryName(exe),UseShellExecute=false,CreateNoWindow=true,
                RedirectStandardInput=true,RedirectStandardOutput=true,RedirectStandardError=true,
                StandardOutputEncoding=Encoding.UTF8,StandardErrorEncoding=Encoding.UTF8
            };
            info.EnvironmentVariables["OPENBLAS_NUM_THREADS"]="1";
            info.EnvironmentVariables["OMP_NUM_THREADS"]="1";
            var clock=Stopwatch.StartNew();
            string image=null;
            int count=0;
            var errors=new StringBuilder();
            Send(new {type="begin",path=current,action=cmd});
            bool plateReady=false;
            object plateSummary=null;
            for(int stage=0;stage<2;stage++){
                if(stage==1){
                    if(!plateReady)break;
                    // 单独进程工作目录和输入只指向板图目录，不传工程或模型。
                    string calibration=Path.Combine(current,"dataset","calibration");
                    info.WorkingDirectory=calibration;
                    info.Arguments="fit --input \""+calibration+"\"";
                    bytes=new byte[0];
                }
                using(var proc=new Process{StartInfo=info}){
                    renderer=proc;
                    if(!proc.Start())throw new InvalidOperationException("未能启动成像器。");
                    await Task.Run(async delegate {
                        var errTask=proc.StandardError.ReadToEndAsync();
                        var input=proc.StandardInput.BaseStream;
                        try {await input.WriteAsync(bytes,0,bytes.Length);}
                        catch(IOException ex){errors.AppendLine(ex.Message);}
                        finally{input.Close();}
                        string line;
                        while((line=await proc.StandardOutput.ReadLineAsync())!=null){
                            try {
                                var msg=Json().Deserialize<Dictionary<string,object>>(line);
                                string kind=TextOf(msg,"event");
                                if(kind=="frame")SendFromWorker(new {type="progress",done=msg["done"],total=msg["total"],camera=msg["camera"],index=msg["index"]});
                                if(kind=="plate")SendFromWorker(new {type="plate",stage=msg["stage"],camera=msg["camera"],done=msg["done"],total=msg["total"]});
                                if(kind=="plate_ready")plateReady=true;
                                if(kind=="calibrated")plateSummary=new {total=msg["total"],fitted=msg["fitted"],checkedCount=msg["checked"]};
                                if(kind=="image")image=TextOf(msg,"data");
                                if(kind=="complete")count=Convert.ToInt32(msg["total"]);
                            }catch(Exception ex){errors.AppendLine(ex.Message);}
                        }
                        proc.WaitForExit();string err=await errTask;
                        if(proc.ExitCode!=0)errors.AppendLine(err);
                    });
                    renderer=null;
                    if(stopping){Send(new {type="stopped",path=current});return;}
                    if(proc.ExitCode!=0||errors.Length>0){
                        string message=errors.ToString().Trim();
                        if(message.Length>1100)message=message.Substring(message.Length-1100);
                        throw new IOException("成像未完成，退出码 "+proc.ExitCode+"。\n"+message);
                    }
                }
            }
            if(plateReady&&plateSummary==null)throw new IOException("独立标定没有返回检测报告。");
            if(preview){
                if(String.IsNullOrEmpty(image))throw new IOException("未收到预览图片。");
                Send(new {type="previewed",data=image,ms=clock.ElapsedMilliseconds});return;
            }
            if(!File.Exists(Path.Combine(current,"input","model.npz"))||!File.Exists(Path.Combine(current,"input","scene.json")))
                throw new IOException("场景文件没有写完。");
            if(cmd=="render"){
                string manifest=Path.Combine(current,"dataset","manifest.json");
                if(!File.Exists(manifest))throw new IOException("缺少完整的采集清单。");
                var meta=Json().Deserialize<Dictionary<string,object>>(File.ReadAllText(manifest,Encoding.UTF8));
                if(!Convert.ToBoolean(meta["complete"])||Convert.ToInt32(meta["frame_count"])!=count||count<1)
                    throw new IOException("清单与实际帧数不符。");
            }
            last=current;
            Send(new {type="finished",path=current,frames=count,action=cmd,ms=clock.ElapsedMilliseconds,plate=plateSummary});
        }
        [DllImport("user32.dll")]
        static extern bool SetProcessDpiAwarenessContext(IntPtr dpi);
        [STAThread] static void Main(string[] args){
            SetProcessDpiAwarenessContext(new IntPtr(-4));
            Application.EnableVisualStyles();
            Application.SetCompatibleTextRenderingDefault(false);
            Application.Run(new Studio(args));
        }
    }
}
