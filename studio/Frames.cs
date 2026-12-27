// 只读本地采集清单、公开帧清单与灰度原片。重放不依赖工程和真值目录。
using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using System.Text.RegularExpressions;
using System.Web.Script.Serialization;
using Microsoft.Web.WebView2.Core;

namespace FlightLab {
    internal sealed class RecordedFrames {
        const string Origin="https://frames.flightlab.local/";
        static readonly Regex SafeName=new Regex(@"\A[A-Za-z0-9_-]{1,100}\z");
        sealed class Photo {
            public string Path;
            public string Type;
        }
        readonly Dictionary<string,Photo> files=new Dictionary<string,Photo>(StringComparer.Ordinal);
        readonly string prefix=Guid.NewGuid().ToString("N")+"/";
        internal readonly List<object> views=new List<object>();
        internal readonly string name;
        internal const string RequestFilter=Origin+"*";
        static string Entry(string folder,string file){
            string path=Path.GetFullPath(Path.Combine(folder,file));
            if(Path.GetDirectoryName(path)!=folder||(File.GetAttributes(path)&FileAttributes.ReparsePoint)!=0)
                throw new InvalidDataException("采集包目录含非法链接。");
            return path;
        }
        static int Count(Dictionary<string,object> map,string key){
            int value;
            if(!Int32.TryParse(Convert.ToString(map[key]),NumberStyles.None,CultureInfo.InvariantCulture,out value)||value<1)
                throw new InvalidDataException("采集计数异常。");
            return value;
        }
        internal RecordedFrames(string file){
            string path=Path.GetFullPath(file);
            if(!String.Equals(Path.GetFileName(path),"manifest.json",StringComparison.OrdinalIgnoreCase)||path.StartsWith(@"\\"))
                throw new InvalidDataException("请选择本机采集目录中的 manifest.json。");
            string folder=Path.GetDirectoryName(path);
            name=new DirectoryInfo(folder).Parent.Name;
            var data=new JavaScriptSerializer().Deserialize<Dictionary<string,object>>(File.ReadAllText(Entry(folder,"manifest.json"),Encoding.UTF8));
            if((string)data["schema"]!="flightlab.forward/1"||!Convert.ToBoolean(data["complete"]))
                throw new InvalidDataException("不支持该格式或本次采集尚未完成。");
            string fmt=(string)data["format"];
            if(fmt!="png"&&fmt!="bmp")throw new InvalidDataException("采集图像格式无效。");
            var seen=new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            string raw=Entry(folder,"raw");
            foreach(object obj in (System.Collections.IEnumerable)data["cameras"]){
                var camera=(Dictionary<string,object>)obj;
                string id=(string)camera["id"];
                if(!SafeName.IsMatch(id)||!seen.Add(id)||Regex.IsMatch(id,@"\A(CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])\z",RegexOptions.IgnoreCase))
                    throw new InvalidDataException("相机名称重复或无效。");
                int width=Count(camera,"width"),height=Count(camera,"height");
                string dir=Entry(raw,id);
                var list=new List<object>();
                using(var reader=new StreamReader(Entry(dir,"frames.csv"),Encoding.UTF8)){
                    if(reader.ReadLine()!="index,timestamp,file")throw new InvalidDataException("帧清单表头不匹配。");
                    string line;int previous=-1;long last=Int64.MinValue;
                    while((line=reader.ReadLine())!=null){
                        var fields=line.Split(',');
                        int i;long time;
                        if(fields.Length!=3||!Int32.TryParse(fields[0],NumberStyles.None,CultureInfo.InvariantCulture,out i)||i<=previous||
                           !Int64.TryParse(fields[1],NumberStyles.AllowLeadingSign,CultureInfo.InvariantCulture,out time)||
                           time<=last||fields[2]!="frame_"+i.ToString("D6",CultureInfo.InvariantCulture)+"."+fmt)
                            throw new InvalidDataException("机位 "+id+" 的帧号、时间或文件名无效。");
                        string source=Entry(dir,fields[2]);
                        string key=prefix+files.Count.ToString(CultureInfo.InvariantCulture)+"."+fmt;
                        files.Add(key,new Photo{Path=source,Type="image/"+fmt});
                        list.Add(new {index=i,ns=fields[1],url=Origin+key});
                        last=time;previous=i;
                    }
                }
                if(list.Count!=Count(camera,"frames"))throw new InvalidDataException("机位 "+id+" 的图像数量与清单不符。");
                views.Add(new {id=id,width=width,height=height,frames=list});
            }
            if(files.Count!=Count(data,"frame_count"))throw new InvalidDataException("原图总数与采集清单不符。");
        }
        // 地址使用内存中分配的序号，不允许网页按文件路径读取数据。
        internal static void Serve(RecordedFrames record,CoreWebView2 web,CoreWebView2WebResourceRequestedEventArgs args){
            string uri=args.Request.Uri;
            Photo photo;
            try{
                if(record!=null&&uri.StartsWith(Origin,StringComparison.Ordinal)&&record.files.TryGetValue(uri.Substring(Origin.Length),out photo)){
                    var info=new FileInfo(photo.Path);
                    if((info.Attributes&FileAttributes.ReparsePoint)==0&&info.Length>0&&info.Length<Int32.MaxValue){
                        var bytes=new MemoryStream(File.ReadAllBytes(photo.Path),false);
                        args.Response=web.Environment.CreateWebResourceResponse(bytes,200,"OK",
                            "Content-Type: "+photo.Type+"\r\nCache-Control: no-store\r\nX-Content-Type-Options: nosniff");
                        return;
                    }
                }
            }catch(IOException){args.Response=web.Environment.CreateWebResourceResponse(null,410,"Gone","");return;}
            catch(UnauthorizedAccessException){args.Response=web.Environment.CreateWebResourceResponse(null,403,"Forbidden","");return;}
            args.Response=web.Environment.CreateWebResourceResponse(null,404,"Not Found","");
        }
    }
}
