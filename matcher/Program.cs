// Usage (from the matcher folder):
//   dotnet run -c Release -- index                 index new tiles from satellite_tiles/
//   dotnet run -c Release -- match                 best crops for every frame -> output/data/matches.csv
//   dotnet run -c Release -- sheet [flat|best]     output/results/contact_sheet.png (frames next to their matches);
//                                                  best: output/results/best_matches.png (also made by all)
//   dotnet run -c Release -- selftest              checks the outline scoring on the video's own frames
//   dotnet run -c Release -- clip full             output/results/video.mp4 (whole video)
//   dotnet run -c Release -- clip 1800-2400 ...    output/results/clip_1800-2400.mp4, one file per range
//   dotnet run -c Release -- refine                moves/zooms/rotates each candidate in matches.csv so its
//                                                  main shape lines up with the frame's (Refine.cs); also
//                                                  as  match --refine  or  all ... --refine
//   dotnet run -c Release -- refinetest            checks the shape alignment on fake tiles
//   dotnet run -c Release -- all [clips]           index + match + sheet, then render the clips, e.g.
//                                                  all full   or   all 0-300 1800-2400
// Any command also takes --video <file> to pick the video; by default the
// newest video file in the project folder is used.
// match and all take weights for the combined matching score (each part is 0-100%):
//   --w-ncc W       brightness-pattern correlation (the original method)    default 1
//   --w-edge W      the frame's edges are in the crop at full strength,     default 1
//                   with few strong extra ones (EdgeScore.cs)
//   --w-tone W      dark on black, light on white                           default 0
//   --w-shape W     the crop's dark/light areas cover the frame's main shape  default 0
//                   (measured by refine only, at 96x72; needs --refine)
//   e.g.  match --w-ncc 2 --w-edge 0.5 --w-tone 1
//   (--w-edge replaced the older --w-outline, --w-fit and --w-clutter)
// Extra parts that only change which crop ranks first (the matching score stays
// the weighted average of the three above). Default 0; negative = penalty:
//   --w-contrast W  strong dark/light difference in the crop
//   --learned       use the weights learned by tune (or rate + learn)
// Tuning: tune opens a page in the browser. Each round tries 5 weight variations
// around the current estimate; for 20 frames you click the best crop they found.
// After every round the weights are refitted from all your picks and saved for
// --learned. Stop with Ctrl+C whenever the weights have settled.
// (rate / learn: the older pairwise version: click the better of two crops,
// then learn fits the weights.)
// Matching runs on the NVIDIA GPU when one is usable; --cpu forces the CPU.
// A weight of 0 leaves that part out (faster). Shortcuts: --method ncc (only
// ncc) or --method edge (only edge); explicit weights after it win.
// Clips use the dashboard layout (1920x1080: comparison, score parts in -1..1,
// world map with where each crop was taken); --simple gives the plain
// side-by-side layout instead.
// clip and all also take --lowframe N: frames are grouped in blocks of N and
// each block shows the best-scoring match among its frames, e.g.
//   all full --lowframe 3
// or --d-lowframe N (dynamic): a block of N frames only holds its best match
// when one of its frames scores below --threshold P (a matching-score %);
// otherwise every frame shows its own match. Without --threshold, the score
// of the weakest 25% of frames is used.
//   clip full --d-lowframe 3 --threshold 78
// or --sequence [COST] (default 4): picks every frame's match for the whole
// video at once, trading a little score for fewer changes of image; each
// change to a different image costs COST ranking points. Higher = calmer.
//   all full --learned --refine --sequence 4
// With refined matches (--refine), clips smooth the crop's position, zoom and
// angle over frames that show the same image: --smooth S (frames, default 2,
// 0 = off).

var rest = new List<string>();
int lowframe = 1, dLowframe = 1;
float? threshold = null;
double sequence = 0;
float wN = 1, wE = 1, wT = 0, wS = 0;
var wX = new float[Extras.Count];   // contrast (may be negative)
bool allowGpu = true, simple = false, refine = false;
double smooth = 2;
bool weightsGiven = false;   // --learned / --w-... / --method: only match and all use them
for (int i = 0; i < args.Length; i++)
{
    if (args[i] == "--video" && i + 1 < args.Length) Paths.VideoOverride = Path.GetFullPath(args[++i]);
    else if (args[i] == "--lowframe")
    {
        if (i + 1 >= args.Length || !int.TryParse(args[++i], out lowframe) || lowframe < 1)
            throw new ArgumentException("--lowframe needs a whole number of 1 or more, e.g. --lowframe 3");
    }
    else if (args[i] == "--cpu") allowGpu = false;
    else if (args[i] == "--simple") simple = true;
    else if (args[i] == "--refine") refine = true;
    else if (args[i] == "--smooth")
    {
        if (i + 1 >= args.Length || !double.TryParse(args[++i], System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out smooth) || smooth < 0)
            throw new ArgumentException("--smooth needs a number of frames, 0 or more (0 = off), e.g. --smooth 3");
    }
    else if (args[i] == "--d-lowframe")
    {
        if (i + 1 >= args.Length || !int.TryParse(args[++i], out dLowframe) || dLowframe < 1)
            throw new ArgumentException("--d-lowframe needs a whole number of 1 or more, e.g. --d-lowframe 3");
    }
    else if (args[i] == "--sequence")
    {
        // The cost is optional: --sequence alone means 4; a following word such as
        // "full" or a frame range is left for the command.
        sequence = 4;
        if (i + 1 < args.Length && double.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out double c))
        {
            i++;
            if (c <= 0) throw new ArgumentException("--sequence needs a cost above 0 (default 4), e.g. --sequence 6");
            sequence = c;
        }
    }
    else if (args[i] == "--threshold")
    {
        if (i + 1 >= args.Length || !float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out float t) || t < 0 || t > 100)
            throw new ArgumentException("--threshold needs a matching score between 0 and 100, e.g. --threshold 78");
        threshold = t;
        i++;
    }
    else if (args[i] == "--method" && i + 1 < args.Length)
    {
        weightsGiven = true;
        switch (args[++i])
        {
            case "ncc": wN = 1; wE = 0; wT = 0; wS = 0; break;
            case "edge": wN = 0; wE = 1; wT = 0; wS = 0; break;
            case "outline": throw new ArgumentException("--method outline is gone: the edge part replaced outline matching. Use --method edge.");
            default: throw new ArgumentException("--method is ncc or edge (or use the --w-... weights)");
        }
    }
    else if (args[i] == "--learned")
    {
        weightsGiven = true;
        var lw = Feedback.LoadLearned();
        wN = lw.Ncc; wE = lw.Edge; wT = lw.Tone; wS = lw.Shape; wX = lw.Extra;
    }
    else if (args[i].StartsWith("--w-") && Extras.Removed.Contains(args[i][4..]))
        throw new ArgumentException($"{args[i]} is gone: brightness, busyness, smoothness and sharpness were removed as score parts.");
    else if (args[i].StartsWith("--w-") && Array.IndexOf(Extras.Names, args[i][4..]) is int xi && xi >= 0)
    {
        weightsGiven = true;
        if (i + 1 >= args.Length || !float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out float v))
            throw new ArgumentException($"{args[i]} needs a number (may be negative), e.g. {args[i]} -0.5");
        wX[xi] = v;
        i++;
    }
    else if (args[i] is "--w-outline" or "--w-fit" or "--w-clutter")
        throw new ArgumentException($"{args[i]} is gone: the edge part replaced outline fit and clutter. Use --w-edge.");
    else if (args[i] is "--w-ncc" or "--w-edge" or "--w-tone" or "--w-shape")
    {
        weightsGiven = true;
        if (i + 1 >= args.Length || !float.TryParse(args[i + 1], System.Globalization.NumberStyles.Float,
                System.Globalization.CultureInfo.InvariantCulture, out float v) || v < 0)
            throw new ArgumentException($"{args[i]} needs a number of 0 or more, e.g. {args[i]} 0.5");
        switch (args[i])
        {
            case "--w-ncc": wN = v; break;
            case "--w-edge": wE = v; break;
            case "--w-shape": wS = v; break;
            default: wT = v; break;
        }
        i++;
    }
    else rest.Add(args[i]);
}

if (lowframe > 1 && dLowframe > 1)
    throw new ArgumentException("Use either --lowframe or --d-lowframe, not both.");
if (threshold != null && dLowframe <= 1)
    throw new ArgumentException("--threshold only applies with --d-lowframe.");
if (sequence > 0 && (lowframe > 1 || dLowframe > 1))
    throw new ArgumentException("--sequence already chooses every frame's match; use it without --lowframe or --d-lowframe.");
var grouping = sequence > 0 ? new Preview.Grouping(Sequence: sequence)
    : dLowframe > 1 ? new Preview.Grouping(dLowframe, true, threshold) : new Preview.Grouping(lowframe);

var cmd = rest.Count > 0 ? rest[0] : "all";
var clipArgs = rest.Skip(1).ToList();
Console.WriteLine($"Project folder: {Paths.Root}");

// Check clip ranges before doing any long work.
if (weightsGiven && cmd is "clip" or "sheet")
{
    var made = File.Exists(Paths.Matches) ? File.ReadLines(Paths.Matches).Skip(1).FirstOrDefault()?.Split(',').ElementAtOrDefault(10) : null;
    Console.WriteLine($"Note: {cmd} only shows the existing matches.csv" + (made != null ? $" (matched with {made})" : "") +
                      "; weights such as --learned only take effect in match or all. To use them, run e.g.  all full --learned --refine");
}
var clips = cmd is "benchindex" or "rate" or "learn" or "tune" or "refine" or "refinetest" ? new() : ParseClips(clipArgs);
var weights = new Weights(wN, wE, wT, wX[0], wS);

switch (cmd)
{
    case "index": Indexer.Run(); break;
    case "benchindex": Indexer.Bench(clipArgs.Count > 0 ? int.Parse(clipArgs[0]) : 200); break;
    case "match":
        Matcher.Run(weights, allowGpu);
        if (refine) Refine.Run();
        break;
    case "refine": Refine.Run(); break;
    case "refinetest": Refine.SelfTest(); break;
    case "rate": Feedback.Rate(clipArgs.Count > 0 ? int.Parse(clipArgs[0]) : 5077); break;
    case "learn": Feedback.Learn(); break;
    case "tune":
        // TUNESIM="ncc,edge,tone,shape,contrast" runs a simulated picker instead of the page (for testing).
        var sim = Environment.GetEnvironmentVariable("TUNESIM")?.Split(',')
            .Select(v => double.Parse(v, System.Globalization.CultureInfo.InvariantCulture)).ToArray();
        Tune.Run(clipArgs.Count > 0 ? int.Parse(clipArgs[0]) : 5077, allowGpu, sim,
                 int.Parse(Environment.GetEnvironmentVariable("TUNEROUNDS") ?? "10"));
        break;
    case "selftest": Outline.SelfTest(); break;
    case "sheet":
        Preview.ContactSheet(clipArgs.FirstOrDefault() == "flat", bestOnly: clipArgs.FirstOrDefault() == "best");
        break;
    case "clip":
        if (clips.Count == 0) { Console.WriteLine("Give 'full' or one or more ranges like 1800-2400."); break; }
        foreach (var (from, to) in clips) Preview.Clip(from, to, grouping, simple, smooth);
        break;
    case "all":
        Indexer.Run();
        Matcher.Run(weights, allowGpu);
        if (refine) Refine.Run();
        Preview.ContactSheet();
        Preview.ContactSheet(bestOnly: true);
        foreach (var (from, to) in clips) Preview.Clip(from, to, grouping, simple, smooth);
        break;
    default:
        Console.WriteLine("Commands: index, match, sheet [flat|best], clip full|FROM-TO..., all [full|FROM-TO...], refine, tune, rate, learn, selftest");
        break;
}

static List<(int from, int? to)> ParseClips(List<string> items)
{
    var res = new List<(int, int?)>();
    foreach (var a in items)
    {
        if (a is "flat" or "best") continue; // belong to "sheet"
        if (a == "full") { res.Add((0, null)); continue; }
        var p = a.Split('-');
        if (p.Length == 2 && int.TryParse(p[0], out int f) && int.TryParse(p[1], out int t) && t > f)
            res.Add((f, t));
        else
            throw new ArgumentException($"Bad clip '{a}'. Use 'full' or FROM-TO in frames, e.g. 1800-2400.");
    }
    return res;
}
